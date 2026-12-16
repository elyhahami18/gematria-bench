#!/bin/bash
# Example Slurm job for the looped-model evaluation on one GPU.
# Fill in your account and partition (or pass them on the sbatch command line).
#   sbatch -A <account> -p <partition> scripts/run_looped_model.sbatch --passes 1 2 3 4 5 6 7 8
#   sbatch -A <account> -p <partition> scripts/run_looped_model.sbatch --passes 3 --empty-think --tag emptythink
#SBATCH -J gematria-loops
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o slurm-%j.out

# Run from the repository root. Activate your environment first, e.g.:
#   uv venv venv && source venv/bin/activate && uv pip install "transformers==5.27.1" torch
source venv/bin/activate
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# If the checkpoint is gated, set HF_TOKEN in your environment (do not commit it).
nvidia-smi -L
python scripts/run_looped_model.py "$@"
