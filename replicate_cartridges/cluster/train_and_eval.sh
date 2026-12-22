#!/bin/bash
# Train one cartridge on all GPUs of the job, then evaluate every saved checkpoint.
# Usage: bash cluster/train_and_eval.sh <dataset> <num_tokens> <run_name> [extra train.py args...]
# Example: bash cluster/train_and_eval.sh longhealth 2048 lh_p2048 --steps 1000
set -euo pipefail
source "$(dirname "$0")/env.sh"
DS=$1; P=$2; NAME=$3; shift 3
TEACHER=${TEACHER:-$DATA/$DS/teacher_diverse}
NGPU=$(nvidia-smi -L | wc -l)
torchrun --standalone --nproc_per_node $NGPU scripts/train.py --model $MODEL --data_dir $DATA/$DS \
  --teacher_dirs $TEACHER/shard* --out_dir $OUT/$NAME --num_tokens $P "$@"
for ck in $OUT/$NAME/step*.pt; do
  [ -f "${ck%.pt}.eval.json" ] && continue
  python scripts/eval_${DS}.py --model $MODEL --data_dir $DATA/$DS --cartridge $ck
done
