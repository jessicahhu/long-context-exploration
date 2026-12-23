#!/bin/bash
# Quick check that the code works on a real GPU with the real model (a few minutes, no training).
# Usage: nlprun -q jag -g 1 -r 40G -c 8 -p standard "bash $PWD/cluster/gpucheck.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p $OUT
pytest tests
python scripts/eval_longhealth.py --data_dir $DATA/longhealth --prefix_tokens 2048 --limit 10 \
  --out $OUT/gpucheck.json
