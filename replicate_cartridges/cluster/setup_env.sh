#!/bin/bash
# One-time setup, run on sc. Installs miniconda + an env under /nlp/scr/$USER (home is only 20 GB).
set -euo pipefail
SCR=/nlp/scr/$USER
if [ ! -d "$SCR/miniconda3" ]; then
  cd "$SCR"
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash Miniconda3-latest-Linux-x86_64.sh -b -p "$SCR/miniconda3"
  rm Miniconda3-latest-Linux-x86_64.sh
fi
source "$SCR/miniconda3/etc/profile.d/conda.sh"
conda create -y -n cartridges python=3.11
conda activate cartridges
pip install -r "$(dirname "$0")/../requirements.txt"
echo "done. activate with: source $SCR/miniconda3/etc/profile.d/conda.sh && conda activate cartridges"
