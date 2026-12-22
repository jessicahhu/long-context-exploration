# Sourced by every job script. Edit paths here.
export SCR=/nlp/scr/$USER
export REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}  # the folder this file lives in
export HF_HOME=$SCR/hf_cache            # model weights (download on scdt, see download.sh)
export DATA=$SCR/cartridges_data        # corpora, synthetic data, teacher targets
# trained cartridges + eval results: next to the repo clone (e.g. ~/jess/cartridges_outputs).
# Home has a 20 GB quota, so weights/data stay on $SCR above.
export OUT=${OUT:-$(dirname "$(dirname "$REPO")")/cartridges_outputs}
export MODEL=${MODEL:-meta-llama/Llama-3.2-3B-Instruct}
export TOKENIZERS_PARALLELISM=false
source $SCR/miniconda3/etc/profile.d/conda.sh
conda activate cartridges
cd $REPO
