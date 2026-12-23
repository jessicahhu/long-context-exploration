#!/bin/bash
# ICL baselines on LongHealth. Results go to $OUT/baselines/.
# Usage: nlprun -q sphinx -g 1 -r 100G -c 16 "bash $PWD/cluster/baseline.sh full"
#        nlprun -q sphinx -g 1 -r 100G -c 16 "bash $PWD/cluster/baseline.sh 8192"   # truncated to 8192 tokens
set -euo pipefail
source "$(dirname "$0")/env.sh"
WHICH=${1:-full}
if [ "$WHICH" = "full" ]; then
  python scripts/eval_longhealth.py --data_dir $DATA/longhealth --icl
else
  python scripts/eval_longhealth.py --data_dir $DATA/longhealth --icl --truncate $WHICH
fi
