"""Write the LongHealth corpus + eval questions to <out_dir>.

    python scripts/prepare_longhealth.py --bench data/raw/longhealth_benchmark_v5.json --out_dir data/longhealth
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cartridges_repro import longhealth  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bench", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--n_patients", type=int, default=10)
ap.add_argument("--tokenizer", default="meta-llama/Llama-3.2-3B-Instruct")
args = ap.parse_args()

bench = longhealth.load(args.bench)
pids = sorted(bench)[: args.n_patients]
os.makedirs(args.out_dir, exist_ok=True)
corpus = longhealth.build_corpus(bench, pids)
with open(os.path.join(args.out_dir, "corpus.txt"), "w") as f:
    f.write(corpus)
with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
    json.dump({"dataset": "longhealth", "patients": pids,
               "description": longhealth.description(len(pids))}, f, indent=1)
qs = longhealth.build_questions(bench, pids)
with open(os.path.join(args.out_dir, "questions.jsonl"), "w") as f:
    for q in qs:
        f.write(json.dumps(q) + "\n")

try:
    from transformers import AutoTokenizer
    n_tok = len(AutoTokenizer.from_pretrained(args.tokenizer)(corpus, add_special_tokens=False)["input_ids"])
except Exception as e:  # tokenizer may need HF auth
    n_tok = f"? ({type(e).__name__})"
print(f"patients={pids}\nquestions={len(qs)}\ncorpus chars={len(corpus)} tokens={n_tok}")
