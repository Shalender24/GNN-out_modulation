#!/bin/bash
# Login node, inside tmux:  bash slurm/download.sh [--limit 1]
source slurm/activate.sh
python scripts/0_download.py "$@"
