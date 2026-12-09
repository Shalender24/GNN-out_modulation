# sourced by every script; run from the repo root
set -eo pipefail
[ -f slurm/env.sh ] || { echo "From the repo root: cp slurm/env.example.sh slurm/env.sh, then edit it"; exit 1; }
source slurm/env.sh
module load $DIP_MODULES
if [ -f "$DIP_VENV/bin/activate" ]; then source "$DIP_VENV/bin/activate"; fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false
