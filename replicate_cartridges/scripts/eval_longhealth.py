"""Evaluate on LongHealth multiple-choice questions (accuracy), for a Cartridge or an ICL baseline.

Cartridge:      python scripts/eval_longhealth.py --data_dir data/longhealth --cartridge outputs/lh_p2048/step001000.pt
Full ICL:       python scripts/eval_longhealth.py --data_dir data/longhealth --icl
Truncated ICL:  python scripts/eval_longhealth.py --data_dir data/longhealth --icl --truncate 8192
Untrained cartridge = KV of the first p corpus tokens (equivalent to truncated ICL, sanity check):
                python scripts/eval_longhealth.py --data_dir data/longhealth --prefix_tokens 2048
"""
import argparse
import json
import os
import sys

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cartridges_repro import longhealth  # noqa: E402
from cartridges_repro.chat import CHAT_KWARGS, stop_token_ids, student_prefix_ids  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
ap.add_argument("--cartridge")
ap.add_argument("--prefix_tokens", type=int)
ap.add_argument("--icl", action="store_true")
ap.add_argument("--truncate", type=int, help="ICL with only the first N corpus tokens")
ap.add_argument("--max_new_tokens", type=int, default=1024)
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--limit", type=int)
ap.add_argument("--out")
args = ap.parse_args()

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(args.model)
qs = [json.loads(line) for line in open(os.path.join(args.data_dir, "questions.jsonl"))][: args.limit]
corpus = open(os.path.join(args.data_dir, "corpus.txt")).read()
corpus_ids = tok(corpus, add_special_tokens=False)["input_ids"]

if args.icl:
    from vllm import LLM, SamplingParams

    if args.truncate:
        corpus = tok.decode(corpus_ids[: args.truncate])
    n_ctx = len(tok(corpus, add_special_tokens=False)["input_ids"])
    llm = LLM(args.model, max_model_len=min(n_ctx + 4096, 131072), enable_prefix_caching=True,
              gpu_memory_utilization=0.9)
    convs = [[{"role": "system", "content": corpus}, {"role": "user", "content": q["prompt"]}] for q in qs]
    outs = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens),
                    chat_template_kwargs=CHAT_KWARGS)
    responses = [o.outputs[0].text for o in outs]
    cfg = llm.llm_engine.model_config.hf_config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_bytes_per_tok = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * 2  # K+V, bf16
    method, cache_tokens = ("truncated_icl" if args.truncate else "icl"), n_ctx
else:
    from transformers import AutoModelForCausalLM

    from cartridges_repro.cartridge import Cartridge
    from cartridges_repro.generate import generate

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(DEVICE).eval()
    if args.cartridge:
        cart, method = Cartridge.load(args.cartridge), "cartridge"
    else:
        ids = torch.tensor([tok.bos_token_id] + corpus_ids[: args.prefix_tokens - 1])
        cart, method = Cartridge.from_prefix(model, ids), "untrained_prefix"
    cart = cart.to(DEVICE)
    prompts = [student_prefix_ids(tok, q["prompt"]) for q in qs]
    gen = generate(model, cart, prompts, stop_token_ids(tok), tok.eos_token_id,
                   max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    responses = tok.batch_decode(gen, skip_special_tokens=True)
    cache_tokens = cart.num_tokens
    kv_bytes_per_tok = cart.size_bytes() / cart.num_tokens

results = []
for q, r in zip(qs, responses):
    ok, picked = longhealth.grade(r, q["options"], q["correct"])
    results.append({**{k: q[k] for k in ("patient", "no", "correct")}, "picked": picked, "ok": ok, "response": r})
acc = sum(r["ok"] for r in results) / len(results)
summary = {"method": method, "cartridge": args.cartridge, "truncate": args.truncate,
           "prefix_tokens": args.prefix_tokens, "n": len(results), "accuracy": acc,
           "cache_tokens": cache_tokens, "cache_gib": cache_tokens * kv_bytes_per_tok / 2**30,
           "unparsed": sum(r["picked"] is None for r in results)}
print(json.dumps(summary, indent=1))
if args.out:
    out = args.out
elif args.cartridge:
    out = os.path.splitext(args.cartridge)[0] + ".eval.json"
else:  # baselines go to $OUT/baselines (set by cluster/env.sh), else next to the data
    base = os.path.join(os.environ["OUT"], "baselines") if os.environ.get("OUT") else args.data_dir
    os.makedirs(base, exist_ok=True)
    out = os.path.join(base, f"longhealth_{method}_{args.truncate or args.prefix_tokens or 'full'}.json")
json.dump({"summary": summary, "results": results}, open(out, "w"), indent=1)
print("wrote", out)
