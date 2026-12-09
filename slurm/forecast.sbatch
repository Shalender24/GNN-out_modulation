#!/bin/bash
#SBATCH --job-name=dip-forecast
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
source slurm/activate.sh
nvidia-smi
python -u scripts/1_forecast.py "$@"
