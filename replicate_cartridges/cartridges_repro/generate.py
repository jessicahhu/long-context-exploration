"""Batched greedy decoding on top of a Cartridge (or any prefix exposing make_cache/num_tokens)."""
from __future__ import annotations

import torch

from .cartridge import forward_with_prefix


@torch.no_grad()
def generate(model, prefix, prompts: list[list[int]], stop_ids: set[int], pad_id: int,
             max_new_tokens: int = 512, batch_size: int = 16) -> list[list[int]]:
    """Greedy-decode each prompt after the prefix. Prompts are left-padded; positions come from
    the mask, so the result is identical to decoding every prompt on its own."""
    device = next(model.parameters()).device
    results: list[list[int]] = [None] * len(prompts)  # type: ignore
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # less padding
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        B = len(idx)
        L = max(len(prompts[i]) for i in idx)
        ids = torch.full((B, L), pad_id, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, L - len(prompts[i]):] = torch.tensor(prompts[i])
            mask[r, L - len(prompts[i]):] = 1
        ids, mask = ids.to(device), mask.to(device)

        out, cache, attn, pos = forward_with_prefix(model, prefix, ids, mask)
        last_pos = pos[:, -1]
        nxt = out.logits[:, -1].argmax(-1)
        gen = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=device)
        stop = torch.tensor(sorted(stop_ids), device=device)
        for _ in range(max_new_tokens):
            for r in range(B):
                if not done[r]:
                    gen[r].append(int(nxt[r]))
            done |= torch.isin(nxt, stop)
            if bool(done.all()):
                break
            attn = torch.cat([attn, attn.new_ones(B, 1)], dim=1)
            last_pos = last_pos + 1
            out = model(input_ids=nxt[:, None], attention_mask=attn, position_ids=last_pos[:, None],
                        past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1].argmax(-1)
        for r, i in enumerate(idx):
            results[i] = [t for t in gen[r] if t not in stop_ids]
        del cache
    return results
