"""Self-Study step 1: synthetic conversations about the corpus (paper Algorithm 1, k=1 turn).

For each example: sample a random token chunk (512-4096 tokens) of the corpus, sample a seed prompt,
let participant A (chunk + seed prompt in context) write a user message, and participant B
(chunk in context, no seed prompt) answer it. Runs with vLLM; shard across GPUs with --shard.

    python scripts/synthesize.py --data_dir data/longhealth --out data/longhealth/synth/shard0.jsonl \
        --n 8192 --shard 0
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cartridges_repro.chat import CHAT_KWARGS  # noqa: E402
from cartridges_repro.seed_prompts import sample_seed_prompt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True, help="dir with corpus.txt and meta.json")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
ap.add_argument("--n", type=int, default=8192, help="examples to generate in this shard")
ap.add_argument("--shard", type=int, default=0, help="also the RNG seed offset")
ap.add_argument("--min_chunk", type=int, default=512)
ap.add_argument("--max_chunk", type=int, default=4096)
ap.add_argument("--seed_mode", choices=["diverse", "single"], default="diverse")
ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--max_question_tokens", type=int, default=256)
ap.add_argument("--max_answer_tokens", type=int, default=768)
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--gpu_mem", type=float, default=0.85)
args = ap.parse_args()

from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
corpus = open(os.path.join(args.data_dir, "corpus.txt")).read()
tok = AutoTokenizer.from_pretrained(args.model)
ids = tok(corpus, add_special_tokens=False)["input_ids"]
print(f"corpus tokens: {len(ids)}")

rng = random.Random(1000 + args.shard)
llm = LLM(args.model, max_model_len=args.max_chunk + 2048, gpu_memory_utilization=args.gpu_mem,
          enable_prefix_caching=True, seed=args.shard)
q_params = SamplingParams(temperature=args.temperature, max_tokens=args.max_question_tokens)
a_params = SamplingParams(temperature=args.temperature, max_tokens=args.max_answer_tokens)

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
done = sum(1 for _ in open(args.out)) if os.path.exists(args.out) else 0  # resume after preemption
for _ in range(done):  # advance the RNG identically to the original run
    L = rng.randint(min(args.min_chunk, len(ids)), min(args.max_chunk, len(ids)))
    rng.randint(0, len(ids) - L)
    sample_seed_prompt(rng, args.seed_mode)
print(f"resuming at {done}/{args.n}")

with open(args.out, "a") as fout:
    while done < args.n:
        n = min(args.batch, args.n - done)
        items = []
        for _ in range(n):
            L = rng.randint(min(args.min_chunk, len(ids)), min(args.max_chunk, len(ids)))
            s = rng.randint(0, len(ids) - L)
            seed_type, seed = sample_seed_prompt(rng, args.seed_mode)
            system = meta["description"] + "\n\n" + tok.decode(ids[s:s + L])
            items.append({"chunk": [s, s + L], "seed_type": seed_type, "system": system, "seed": seed})

        # A: chunk + seed prompt -> user message
        convs = [[{"role": "system", "content": it["system"]}, {"role": "user", "content": it["seed"]}]
                 for it in items]
        outs = llm.chat(convs, q_params, chat_template_kwargs=CHAT_KWARGS, use_tqdm=True)
        for it, o in zip(items, outs):
            it["question"] = o.outputs[0].text.strip()
        # B: chunk (no seed prompt) + A's message -> assistant answer
        convs = [[{"role": "system", "content": it["system"]}, {"role": "user", "content": it["question"]}]
                 for it in items]
        outs = llm.chat(convs, a_params, chat_template_kwargs=CHAT_KWARGS, use_tqdm=True)
        for it, o in zip(items, outs):
            fout.write(json.dumps({"chunk": it["chunk"], "seed_type": it["seed_type"],
                                   "question": it["question"], "answer": o.outputs[0].text.strip(),
                                   "finish_reason": o.outputs[0].finish_reason}) + "\n")
        fout.flush()
        done += n
        print(f"{done}/{args.n}")
