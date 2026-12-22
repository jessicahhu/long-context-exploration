"""Correctness checks on a tiny random Llama (CPU, fp32). Run: pytest replicate_cartridges/tests"""
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from cartridges_repro.cartridge import Cartridge, forward_with_prefix
from cartridges_repro.generate import generate
from cartridges_repro.losses import topk_distill_loss

torch.manual_seed(0)


def tiny_model():
    cfg = LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    return LlamaForCausalLM(cfg).eval()


def test_prefix_init_matches_icl():
    """A cartridge initialized from tokens P (untrained) must equal having P in context."""
    model = tiny_model()
    prefix = torch.randint(0, 97, (20,))
    x = torch.randint(0, 97, (2, 7))
    cart = Cartridge.from_prefix(model, prefix)
    with torch.no_grad():
        out, *_ = forward_with_prefix(model, cart, x, torch.ones_like(x))
        ref = model(torch.cat([prefix.expand(2, -1), x], 1)).logits[:, 20:]
    assert torch.allclose(out.logits, ref, atol=1e-4)


def test_right_padding_does_not_change_logits():
    model = tiny_model()
    cart = Cartridge.from_prefix(model, torch.randint(0, 97, (10,)))
    x = torch.randint(0, 97, (1, 6))
    padded = torch.cat([x, torch.zeros(1, 3, dtype=torch.long)], 1)
    mask = torch.tensor([[1] * 6 + [0] * 3])
    with torch.no_grad():
        a, *_ = forward_with_prefix(model, cart, x, torch.ones_like(x))
        b, *_ = forward_with_prefix(model, cart, padded, mask)
    assert torch.allclose(a.logits, b.logits[:, :6], atol=1e-5)


def test_gradients_reach_cartridge_only():
    model = tiny_model()
    for p in model.parameters():
        p.requires_grad_(False)
    cart = Cartridge.from_prefix(model, torch.randint(0, 97, (12,)))
    x = torch.randint(0, 97, (2, 5))
    out, *_ = forward_with_prefix(model, cart, x, torch.ones_like(x))
    out.logits.sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in cart.parameters())
    assert cart.trainable_keys[0].shape[1] == 11  # attention sink (position 0) is frozen


def test_batched_generate_matches_single():
    model = tiny_model()
    cart = Cartridge.from_prefix(model, torch.randint(0, 97, (15,)))
    prompts = [torch.randint(0, 97, (n,)).tolist() for n in (3, 8, 5)]
    batched = generate(model, cart, prompts, stop_ids={96}, pad_id=0, max_new_tokens=10, batch_size=3)
    single = [generate(model, cart, [p], stop_ids={96}, pad_id=0, max_new_tokens=10)[0] for p in prompts]
    assert batched == single


def test_save_load_roundtrip(tmp_path):
    model = tiny_model()
    cart = Cartridge.from_prefix(model, torch.randint(0, 97, (9,)))
    cart.save(tmp_path / "c.pt")
    cart2 = Cartridge.load(tmp_path / "c.pt")
    for i in range(cart.num_layers):
        for a, b in zip(cart.layer_kv(i, torch.bfloat16), cart2.layer_kv(i, torch.bfloat16)):
            assert torch.equal(a, b)  # saved in bf16, exact at serving precision


def test_topk_loss_equals_kl_with_full_vocab():
    s, t = torch.randn(2, 4, 11), torch.randn(2, 4, 11)
    lp_t = F.log_softmax(t, -1)
    ids = torch.arange(11).expand(2, 4, 11)
    mask = torch.ones(2, 4)
    loss = topk_distill_loss(s, ids, lp_t, mask)
    kl = F.kl_div(F.log_softmax(s, -1), lp_t, log_target=True, reduction="none").sum(-1).mean()
    entropy = -(lp_t.exp() * lp_t).sum(-1).mean()
    assert torch.allclose(loss, kl + entropy, atol=1e-5)
