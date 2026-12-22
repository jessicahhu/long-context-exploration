#!/bin/bash
# Self-Study data: one synthesis + teacher-scoring process per GPU, in parallel.
# Usage (inside an nlprun job with N GPUs):  bash cluster/synth_and_teacher.sh <dataset> <examples_per_gpu> [seed_mode]
# Safe to rerun after preemption: both stages resume where they stopped.
set -euo pipefail
source "$(dirname "$0")/env.sh"
DS=${1:-longhealth}; PER_GPU=${2:-8192}; SEED_MODE=${3:-diverse}
TAG=${SEED_MODE}
NGPU=$(nvidia-smi -L | wc -l)
mkdir -p $DATA/$DS/synth_$TAG $DATA/$DS/teacher_$TAG logs
for g in $(seq 0 $((NGPU-1))); do
  (
    CUDA_VISIBLE_DEVICES=$g python scripts/synthesize.py --model $MODEL --data_dir $DATA/$DS \
      --out $DATA/$DS/synth_$TAG/shard$g.jsonl --n $PER_GPU --shard $g --seed_mode $SEED_MODE
    CUDA_VISIBLE_DEVICES=$g python scripts/teacher_logprobs.py --model $MODEL --data_dir $DATA/$DS \
      --synth $DATA/$DS/synth_$TAG/shard$g.jsonl --out_dir $DATA/$DS/teacher_$TAG/shard$g
  ) > logs/synth_${DS}_${TAG}_gpu$g.log 2>&1 &
done
wait
echo "done: $DATA/$DS/teacher_$TAG"
