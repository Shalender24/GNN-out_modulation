#!/bin/bash
#SBATCH --job-name=dip-analyze
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
source slurm/activate.sh
python -u "scripts/$1.py" "${@:2}"
