#!/bin/bash
# bash slurm/submit.sh forecast [args]   |   bash slurm/submit.sh analyze 2_tune [args]
set -e
source slurm/env.sh
mkdir -p logs
kind=$1; shift
gpu=()
if [ "$kind" = forecast ]; then gpu=(--gres=gpu:$DIP_GPU); fi
sbatch --account="$DIP_ACCOUNT" "${gpu[@]}" "slurm/$kind.sbatch" "$@"
