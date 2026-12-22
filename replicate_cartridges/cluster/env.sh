# Sourced by every job script. Edit paths here.
export SCR=/nlp/scr/$USER
export REPO=${REPO:-$SCR/long-context-exploration/replicate_cartridges}
export HF_HOME=$SCR/hf_cache            # model weights (download on scdt, see download.sh)
export DATA=$SCR/cartridges_data        # corpora, synthetic data, teacher targets
export OUT=$SCR/cartridges_outputs      # trained cartridges + eval results
export MODEL=${MODEL:-meta-llama/Llama-3.2-3B-Instruct}
export TOKENIZERS_PARALLELISM=false
source $SCR/miniconda3/etc/profile.d/conda.sh
conda activate cartridges
cd $REPO
