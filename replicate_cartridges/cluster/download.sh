#!/bin/bash
# Run on scdt (the data-transfer node), not sc:  ssh scdt; bash cluster/download.sh
# Llama 3.x is gated: accept the license on huggingface.co and run `huggingface-cli login` first.
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p $DATA/raw
huggingface-cli download $MODEL --exclude "original/*"
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct --exclude "original/*"
wget -q -O $DATA/raw/longhealth_benchmark_v5.json \
  https://raw.githubusercontent.com/kbressem/LongHealth/main/data/benchmark_v5.json
python scripts/prepare_longhealth.py --bench $DATA/raw/longhealth_benchmark_v5.json \
  --out_dir $DATA/longhealth --tokenizer $MODEL
