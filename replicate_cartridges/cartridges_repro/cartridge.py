"""A Cartridge: a trainable KV cache prepended to a frozen causal LM (paper Section 3.2).

The cartridge holds, for every layer, keys and values of shape [n_kv_heads, p, head_dim].
They are fed to a Hugging Face model through a fresh DynamicCache on every forward pass, so
gradients flow from the loss into the key/value tensors while the model stays frozen.

Position 0 (the BOS "attention sink") is kept frozen by default (paper Appendix A.1, Fig. 10).
"""
from __future__ import annotations

import torch
from torch import nn
from transformers import DynamicCache


def _cache_kv(cache, layer: int):
    """Read (keys, values) of one layer from a DynamicCache across transformers versions."""
    if hasattr(cache, "layers"):  # transformers >= 4.56
        return cache.layers[layer].keys, cache.layers[layer].values
    return cache.key_cache[layer], cache.value_cache[layer]


class Cartridge(nn.Module):
    def __init__(self, keys: list[torch.Tensor], values: list[torch.Tensor], num_frozen: int = 1):
        """keys/values: per layer, tensors of shape [n_kv_heads, p, head_dim]."""
        super().__init__()
        assert len(keys) == len(values)
        self.num_layers = len(keys)
        self.num_frozen = num_frozen
        self.num_tokens = keys[0].shape[1]
        self.trainable_keys = nn.ParameterList(
            [nn.Parameter(k[:, num_frozen:].detach().float().clone()) for k in keys]
        )
        self.trainable_values = nn.ParameterList(
            [nn.Parameter(v[:, num_frozen:].detach().float().clone()) for v in values]
        )
        for i, (k, v) in enumerate(zip(keys, values)):
            self.register_buffer(f"frozen_k_{i}", k[:, :num_frozen].detach().float().clone())
            self.register_buffer(f"frozen_v_{i}", v[:, :num_frozen].detach().float().clone())

    # ------------------------------------------------------------------ construction
    @classmethod
    @torch.no_grad()
    def from_prefix(cls, model, input_ids: torch.Tensor, num_frozen: int = 1) -> "Cartridge":
        """Initialize from the KV cache of real tokens (e.g. BOS + first p-1 corpus tokens).

        With no training, this cartridge is exactly equivalent to having those tokens in context.
        """
        if input_ids.dim() == 1:
            input_ids = input_ids[None]
        out = model(input_ids=input_ids.to(model.device), use_cache=True)
        cache = out.past_key_values
        n_layers = model.config.num_hidden_layers
        keys, values = zip(*(_cache_kv(cache, i) for i in range(n_layers)))
        return cls([k[0] for k in keys], [v[0] for v in values], num_frozen=num_frozen)

    @classmethod
    @torch.no_grad()
    def random_vectors(cls, model, bos_id: int, num_tokens: int, num_frozen: int = 1) -> "Cartridge":
        """Ablation init: component-wise standard normal vectors (sink still from the BOS token)."""
        sink = cls.from_prefix(model, torch.tensor([bos_id]), num_frozen=1)
        keys, values = [], []
        for i in range(sink.num_layers):
            k0, v0 = sink.layer_kv(i, torch.float32)
            n_kv, _, hd = k0.shape
            keys.append(torch.cat([k0, torch.randn(n_kv, num_tokens - 1, hd, device=k0.device)], 1))
            values.append(torch.cat([v0, torch.randn(n_kv, num_tokens - 1, hd, device=v0.device)], 1))
        return cls(keys, values, num_frozen=num_frozen)

    # ------------------------------------------------------------------ use
    def layer_kv(self, i: int, dtype: torch.dtype):
        k = torch.cat([getattr(self, f"frozen_k_{i}"), self.trainable_keys[i]], dim=1).to(dtype)
        v = torch.cat([getattr(self, f"frozen_v_{i}"), self.trainable_values[i]], dim=1).to(dtype)
        return k, v

    def make_cache(self, batch_size: int, dtype: torch.dtype) -> DynamicCache:
        """A fresh cache (the model appends to it in place) holding the cartridge for a batch."""
        cache = DynamicCache()
        for i in range(self.num_layers):
            k, v = self.layer_kv(i, dtype)
            cache.update(
                k.unsqueeze(0).expand(batch_size, -1, -1, -1),
                v.unsqueeze(0).expand(batch_size, -1, -1, -1),
                i,
            )
        return cache

    def size_bytes(self, bytes_per_elem: int = 2) -> int:
        """Serving memory of the cartridge (bf16 by default): same as a p-token KV cache."""
        k, _ = self.layer_kv(0, torch.float32)
        return 2 * self.num_layers * k.numel() * bytes_per_elem

    # ------------------------------------------------------------------ io
    def save(self, path: str, dtype: torch.dtype = torch.bfloat16, **meta):
        """Saved in bf16 by default (what serving uses; half the disk of fp32)."""
        sd = {k: v.to(dtype) for k, v in self.state_dict().items()}
        torch.save({"state_dict": sd, "num_layers": self.num_layers,
                    "num_frozen": self.num_frozen, "meta": meta}, path)

    @classmethod
    def load(cls, path: str, map_location="cpu") -> "Cartridge":
        ckpt = torch.load(path, map_location=map_location)
        sd, n, nf = ckpt["state_dict"], ckpt["num_layers"], ckpt["num_frozen"]
        keys = [torch.cat([sd[f"frozen_k_{i}"], sd[f"trainable_keys.{i}"]], 1) for i in range(n)]
        values = [torch.cat([sd[f"frozen_v_{i}"], sd[f"trainable_values.{i}"]], 1) for i in range(n)]
        return cls(keys, values, num_frozen=nf)


def forward_with_prefix(model, prefix: Cartridge, input_ids, attention_mask, hidden_only=False):
    """Run `model` on a (right- or left-padded) batch that follows the cartridge.

    Positions are computed explicitly from the mask so that padding never shifts RoPE positions:
    the first real token of each row sits at position p, exactly as if it followed p real tokens.
    """
    B = input_ids.shape[0]
    p = prefix.num_tokens
    dtype = next(model.parameters()).dtype
    cache = prefix.make_cache(B, dtype)
    attn = torch.cat([attention_mask.new_ones(B, p), attention_mask], dim=1)
    pos = p + (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    body = model.model if hidden_only else model
    out = body(input_ids=input_ids, attention_mask=attn, position_ids=pos,
               past_key_values=cache, use_cache=True)
    return out, cache, attn, pos
