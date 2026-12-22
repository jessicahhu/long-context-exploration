# Replicating Cartridges (Eyuboglu et al., 2025) from scratch

An independent implementation of *Cartridges: Lightweight and general-purpose long context
representations via self-study* (arXiv:2506.06266). It does not use the authors' codebase.

| Paper | Here |
|---|---|
| Cartridge = trainable KV cache, frozen model (§3.2) | [cartridges_repro/cartridge.py](cartridges_repro/cartridge.py) |
| Init from KV of first p corpus tokens; frozen attention sink (§5.3, App. A.1) | `Cartridge.from_prefix`, `num_frozen=1` |
| Self-Study data: chunk 512–4096 tok + 5 seed-prompt types, A asks / B answers (Alg. 1, App. C) | [scripts/synthesize.py](scripts/synthesize.py), [cartridges_repro/seed_prompts.py](cartridges_repro/seed_prompts.py) |
| Context distillation, teacher = model with chunk in context (Eq. 3) | [scripts/teacher_logprobs.py](scripts/teacher_logprobs.py) (top-20), [cartridges_repro/losses.py](cartridges_repro/losses.py) |
| Training: batch 64, max seq 1024, one epoch (Fig. 5) | [scripts/train.py](scripts/train.py) |
| LongHealth, 10-patient panel, multiple-choice accuracy (App. D.2) | [scripts/eval_longhealth.py](scripts/eval_longhealth.py) |

`tests/` checks the key invariant: an **untrained** cartridge made from tokens P produces exactly
the same logits as having P in context. It also checks that gradients reach only the cartridge,
and that batched decoding equals one-at-a-time decoding. Run `pytest tests` before changing the core.

## Pipeline

```
corpus.txt ──synthesize.py (vLLM)──► synth/*.jsonl ──teacher_logprobs.py──► teacher/*.pt ──train.py──► stepN.pt ──eval_*.py──► stepN.eval.json
```

Teacher targets are stored once and reused for every cartridge size and learning rate.

## Running on the Stanford NLP cluster

```bash
# 1. once, on sc
git clone <this repo>   # anywhere; code is small, data/outputs go to /nlp/scr/$USER
bash cluster/setup_env.sh

# 2. on scdt (large downloads go there). Llama is gated: run `huggingface-cli login` first.
bash cluster/download.sh                  # weights -> $HF_HOME, LongHealth -> $DATA/longhealth

# 3. on sc: synthetic data + teacher targets (8 GPUs x 8192 = 65k examples ≈ 1000 steps)
nlprun -q sphinx -g 8 -r 200G -c 32 'bash cluster/synth_and_teacher.sh longhealth 8192'

# 4. baselines (1 GPU)
nlprun -q sphinx -g 1 -r 100G -c 16 'source cluster/env.sh && python scripts/eval_longhealth.py --data_dir $DATA/longhealth --icl'
nlprun -q sphinx -g 1 -r 100G -c 16 'source cluster/env.sh && python scripts/eval_longhealth.py --data_dir $DATA/longhealth --icl --truncate 8192'

# 5. train + eval a cartridge (restartable, so sphinx-lo is fine)
nlprun -q sphinx -g 8 -r 200G -c 32 'bash cluster/train_and_eval.sh longhealth 2048 lh_p2048 --steps 1000'
```

Paths are set in [cluster/env.sh](cluster/env.sh). `MODEL=meta-llama/Llama-3.1-8B-Instruct bash ...` switches
to the 8B model. Check `nlprun --help` for the low-priority / sphinx-lo and job-name/log flags. Post runs
in #sphinxes. Prefer sphinx3–8 (80 GB A100s).

## Experiments, in order

1. **Sanity:** `eval_longhealth.py --prefix_tokens 2048` (untrained cartridge) should match `--icl --truncate 2048`.
2. **Main result (Fig. 4, LongHealth):** ICL, truncated ICL at several sizes, and cartridges with
   p ∈ {128, 512, 2048, 8192}. Plot accuracy against `cache_gib` from the eval summaries.
3. **Scaling self-study compute (Fig. 5):** accuracy for each saved `stepN.pt`.
4. **Ablations (§5.3):**
   - objective: `--objective ntp`
   - seed prompts: `synth_and_teacher.sh longhealth 8192 single`, then `TEACHER=$DATA/longhealth/teacher_single`
   - init: `--init random_vectors` or `--init text:<file>`
   - attention sink: `--train_sink`
5. Next: MTOB (long-context extrapolation), QASPER, composition. These need their own `prepare_*`/`eval_*` scripts.

## Known differences from the paper / choices to check

- The paper does not give the learning rate. The default `--lr 2e-2` is a guess; sweep {5e-3, 2e-2, 5e-2} on p=2048 first.
- The loss covers assistant (answer) tokens only. Eq. 3 is written over all tokens of x.
- Sampling temperature (0.6) and max answer length (768) are not specified in the paper.
- The teacher distribution is truncated to the top-20 tokens. The paper says "top output probabilities" without giving k.
- Which 10 LongHealth patients the paper used is not stated. Here: patient_01–10.
