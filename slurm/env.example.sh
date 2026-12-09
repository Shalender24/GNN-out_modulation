# Copy to slurm/env.sh and edit. Cluster values are NOT verified; check your cluster's docs.
export DIP_ACCOUNT=def-CHANGEME
# 10 GB GPU slice. Likely names: a100_2g.10gb:1 (A100 clusters), h100_1g.10gb:1 (H100 clusters).
# See what yours calls it:  sinfo -o "%G" | sort -u
export DIP_GPU=a100_2g.10gb:1
export DIP_MODULES="python/3.11 cuda cudnn"
export DIP_VENV=$HOME/dip-venv
export DIP_DATA=$SCRATCH/dip/data        # $SCRATCH is purged periodically
export DIP_OUT=$SCRATCH/dip/outputs
