#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
python scripts/eval_longhealth.py --model "$MODEL" --data_dir "$DATA/longhealth" "$@"
