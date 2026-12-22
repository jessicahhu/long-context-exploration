"""Self-Study step 2b: train a Cartridge with the context-distillation objective (paper Eq. 3).

Single GPU:   python scripts/train.py --data_dir data/longhealth --teacher_dirs data/longhealth/teacher/* \
                  --out_dir outputs/lh_p2048 --num_tokens 2048
Multi GPU:    torchrun --nproc_per_node 8 scripts/train.py ...   (gradients all-reduced manually)

Restartable: rerunning with the same --out_dir resumes from out_dir/last.pt (use with sphinx-lo).
"""
import argparse
import functools
import glob
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cartridges_repro.cartridge import Cartridge, forward_with_prefix  # noqa: E402
from cartridges_repro.losses import next_token_loss, topk_distill_loss  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True, help="dir with corpus.txt (for initialization)")
ap.add_argument("--teacher_dirs", nargs="+", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
ap.add_argument("--num_tokens", type=int, default=2048, help="cartridge size p")
ap.add_argument("--init", default="first_k",
                help="first_k | random_vectors | text:<path> (KV of the first p tokens of that text)")
ap.add_argument("--train_sink", action="store_true", help="ablation: make the first token trainable")
ap.add_argument("--objective", choices=["distill", "ntp"], default="distill")
ap.add_argument("--lr", type=float, default=2e-2)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--global_batch", type=int, default=64)
ap.add_argument("--micro_batch", type=int, default=4)
ap.add_argument("--save_every", type=int, default=250)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--clip", type=float, default=0.0, help="grad-norm clipping (0 = off)")
args = ap.parse_args()

# ---------------------------------------------------------------- distributed setup
distributed = "RANK" in os.environ
if distributed:
    dist.init_process_group("nccl")
rank = dist.get_rank() if distributed else 0
world = dist.get_world_size() if distributed else 1
local_rank = int(os.environ.get("LOCAL_RANK", 0))
if torch.cuda.is_available():
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
else:  # CPU smoke tests only
    device = torch.device("cpu")
assert args.global_batch % world == 0
log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.manual_seed(args.seed)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                             attn_implementation="sdpa").to(device).eval()
for p in model.parameters():
    p.requires_grad_(False)

# ---------------------------------------------------------------- data
files = sorted(f for d in args.teacher_dirs for f in glob.glob(os.path.join(d, "*.pt")))
data = [ex for f in files for ex in torch.load(f)]
N = len(data)
log(f"{N} training examples from {len(files)} files; "
    f"{args.steps * args.global_batch / N:.2f} epochs")


@functools.lru_cache(maxsize=2)
def epoch_perm(epoch):
    return torch.randperm(N, generator=torch.Generator().manual_seed(args.seed * 100003 + epoch)).tolist()


def global_indices(step):
    """Deterministic indices for a step (so resuming reproduces the data order)."""
    gs = range(step * args.global_batch, (step + 1) * args.global_batch)
    return [epoch_perm(g // N)[g % N] for g in gs]


def collate(exs):
    L = max(len(e["input_ids"]) for e in exs)
    T = max(len(e["input_ids"]) - e["ans_start"] for e in exs)
    k = exs[0]["topk_ids"].shape[1]
    ids = torch.full((len(exs), L), tok.eos_token_id, dtype=torch.long)
    mask = torch.zeros((len(exs), L), dtype=torch.long)
    pos = torch.zeros((len(exs), T), dtype=torch.long)  # positions whose logits are trained
    tgt = torch.zeros((len(exs), T), dtype=torch.long)
    t_ids = torch.zeros((len(exs), T, k), dtype=torch.long)
    t_lp = torch.full((len(exs), T, k), -1e4)
    tmask = torch.zeros((len(exs), T))
    for r, e in enumerate(exs):
        n, a = len(e["input_ids"]), e["ans_start"]
        ids[r, :n] = e["input_ids"].long(); mask[r, :n] = 1
        t = n - a
        pos[r, :t] = torch.arange(a - 1, n - 1)
        tgt[r, :t] = e["input_ids"][a:].long()
        t_ids[r, :t] = e["topk_ids"].long(); t_lp[r, :t] = e["topk_lp"].float(); tmask[r, :t] = 1
    return [x.to(device) for x in (ids, mask, pos, tgt, t_ids, t_lp, tmask)]


# ---------------------------------------------------------------- cartridge + optimizer
os.makedirs(args.out_dir, exist_ok=True)
last = os.path.join(args.out_dir, "last.pt")
num_frozen = 0 if args.train_sink else 1
if args.init == "first_k":
    corpus_ids = tok(open(os.path.join(args.data_dir, "corpus.txt")).read(), add_special_tokens=False)["input_ids"]
    init_ids = torch.tensor([tok.bos_token_id] + corpus_ids[: args.num_tokens - 1])
    cart = Cartridge.from_prefix(model, init_ids, num_frozen=num_frozen)
elif args.init == "random_vectors":
    cart = Cartridge.random_vectors(model, tok.bos_token_id, args.num_tokens, num_frozen=num_frozen)
elif args.init.startswith("text:"):
    text_ids = tok(open(args.init[5:]).read(), add_special_tokens=False)["input_ids"]
    assert len(text_ids) >= args.num_tokens - 1, "init text too short"
    init_ids = torch.tensor([tok.bos_token_id] + text_ids[: args.num_tokens - 1])
    cart = Cartridge.from_prefix(model, init_ids, num_frozen=num_frozen)
else:
    raise ValueError(args.init)
cart = cart.to(device)
opt = torch.optim.AdamW(cart.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
start_step = 0
if os.path.exists(last):
    ck = torch.load(last, map_location=device)
    cart.load_state_dict(ck["cartridge"]); opt.load_state_dict(ck["opt"]); start_step = ck["step"]
    log(f"resumed from step {start_step}")
log(f"cartridge: p={cart.num_tokens}, {sum(p.numel() for p in cart.parameters())/1e6:.1f}M trainable, "
    f"{cart.size_bytes()/2**30:.3f} GiB (bf16)")
if rank == 0:
    json.dump(vars(args), open(os.path.join(args.out_dir, "args.json"), "w"), indent=1)


def save(step):
    if rank != 0:
        return
    cart.save(os.path.join(args.out_dir, f"step{step:06d}.pt"), step=step, model=args.model)
    torch.save({"cartridge": cart.state_dict(), "opt": opt.state_dict(), "step": step}, last + ".tmp")
    os.replace(last + ".tmp", last)


# ---------------------------------------------------------------- train
metrics = open(os.path.join(args.out_dir, "metrics.jsonl"), "a") if rank == 0 else None
for step in range(start_step, args.steps):
    t0 = time.time()
    idx = global_indices(step)
    my = [data[i] for i in idx[rank::world]]
    # normalize by the number of answer tokens in the whole global batch
    n_tok = torch.tensor(float(sum(len(e["input_ids"]) - e["ans_start"] for e in my)), device=device)
    if distributed:
        dist.all_reduce(n_tok)
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for m in range(0, len(my), args.micro_batch):
        ids, mask, pos, tgt, t_ids, t_lp, tmask = collate(my[m:m + args.micro_batch])
        out, *_ = forward_with_prefix(model, cart, ids, mask, hidden_only=True)
        h = out.last_hidden_state.gather(1, pos[..., None].expand(-1, -1, out.last_hidden_state.shape[-1]))
        logits = model.lm_head(h)
        if args.objective == "distill":
            loss = topk_distill_loss(logits, t_ids, t_lp, tmask)
        else:
            loss = next_token_loss(logits, tgt, tmask)
        scaled = loss * tmask.sum() / n_tok
        scaled.backward()
        total += scaled.item()
    if distributed:
        for p in cart.parameters():
            dist.all_reduce(p.grad)
        t = torch.tensor(total, device=device); dist.all_reduce(t); total = float(t)
    gnorm = float(torch.nn.utils.clip_grad_norm_(cart.parameters(), args.clip if args.clip > 0 else float("inf")))
    opt.step()
    if rank == 0:
        rec = {"step": step + 1, "loss": total, "grad_norm": gnorm, "sec": time.time() - t0}
        metrics.write(json.dumps(rec) + "\n"); metrics.flush()
        if (step + 1) % 10 == 0 or step == start_step:
            log(rec)
        if not math.isfinite(total):
            raise RuntimeError("non-finite loss")
    if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
        save(step + 1)

if rank == 0 and os.path.exists(last) and start_step < args.steps:
    os.remove(last)  # resume state (fp32 + Adam, ~6x a checkpoint) is not needed once training is done

if distributed:
    dist.destroy_process_group()
