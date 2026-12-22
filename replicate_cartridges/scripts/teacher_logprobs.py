"""Self-Study step 2a: score each synthetic answer with the teacher (model with the chunk in context)
and store its top-k next-token distribution at every answer position (paper Section 4.2).

Each saved example holds the *student* token sequence (no chunk) plus the teacher targets, so
training never needs the long teacher context again, and every cartridge size reuses one dataset.

    python scripts/teacher_logprobs.py --data_dir data/longhealth \
        --synth data/longhealth/synth/shard0.jsonl --out_dir data/longhealth/teacher/shard0
"""
import argparse
import json
import os
import sys

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cartridges_repro.chat import answer_ids, student_prefix_ids, teacher_prefix_ids  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--synth", required=True, help="jsonl from synthesize.py")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
ap.add_argument("--topk", type=int, default=20)
ap.add_argument("--max_len", type=int, default=1024, help="max student sequence length")
ap.add_argument("--tokens_per_batch", type=int, default=32768)
ap.add_argument("--examples_per_file", type=int, default=4096)
args = ap.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
tok = AutoTokenizer.from_pretrained(args.model)
corpus_ids = tok(open(os.path.join(args.data_dir, "corpus.txt")).read(), add_special_tokens=False)["input_ids"]
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                             attn_implementation="sdpa").to(DEVICE).eval()
pad = tok.eos_token_id

rows = [json.loads(line) for line in open(args.synth)]
examples, skipped = [], 0
for r in rows:
    if not r["question"] or not r["answer"]:
        skipped += 1
        continue
    s, e = r["chunk"]
    system = meta["description"] + "\n\n" + tok.decode(corpus_ids[s:e])
    tp = teacher_prefix_ids(tok, system, r["question"])
    sp = student_prefix_ids(tok, r["question"])
    ans = answer_ids(tok, r["answer"])
    room = args.max_len - len(sp)
    if room < 16:
        skipped += 1
        continue
    ans = ans[:room]
    examples.append({"tp": tp, "sp": sp, "ans": ans})
print(f"{len(examples)} examples, {skipped} skipped")

os.makedirs(args.out_dir, exist_ok=True)
existing = sorted(f for f in os.listdir(args.out_dir) if f.endswith(".pt"))
start = len(existing) * args.examples_per_file  # resume at file granularity

buf, file_idx = [], len(existing)


def flush():
    global buf, file_idx
    if buf:
        torch.save(buf, os.path.join(args.out_dir, f"part{file_idx:04d}.pt"))
        file_idx += 1
        buf = []


i = start
with torch.no_grad():
    while i < len(examples):
        # pack a batch under the token budget
        batch, max_len = [], 0
        while i < len(examples):
            L = len(examples[i]["tp"]) + len(examples[i]["ans"])
            if batch and max(max_len, L) * (len(batch) + 1) > args.tokens_per_batch:
                break
            batch.append(examples[i]); max_len = max(max_len, L); i += 1
        ids = torch.full((len(batch), max_len), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, ex in enumerate(batch):
            seq = ex["tp"] + ex["ans"]
            ids[r, :len(seq)] = torch.tensor(seq); mask[r, :len(seq)] = 1
        h = model.model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).last_hidden_state
        for r, ex in enumerate(batch):
            T, t0 = len(ex["ans"]), len(ex["tp"]) - 1  # logits at t0+j predict ans[j]
            lp = torch.log_softmax(model.lm_head(h[r, t0:t0 + T]).float(), dim=-1)
            top_lp, top_ids = lp.topk(args.topk, dim=-1)
            buf.append({
                "input_ids": torch.tensor(ex["sp"] + ex["ans"], dtype=torch.int32),
                "ans_start": len(ex["sp"]),
                "topk_ids": top_ids.to(torch.int32).cpu(),
                "topk_lp": top_lp.to(torch.float16).cpu(),
            })
            if len(buf) == args.examples_per_file:
                flush()
        print(f"{i}/{len(examples)}", flush=True)
flush()
