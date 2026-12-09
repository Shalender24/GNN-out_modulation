#!/bin/bash
# Login node, once:  bash slurm/setup.sh
source slurm/activate.sh
if [ ! -f "$DIP_VENV/bin/activate" ]; then
  virtualenv --no-download "$DIP_VENV"
  source "$DIP_VENV/bin/activate"
fi
pip install --upgrade pip
pip install "jax[cuda12]"   # GPU build; plain "jax" is CPU-only
pip install -r requirements.txt
pip install "keisler-2022 @ git+https://github.com/rkeisler/keisler-2022@d46ba88e49ed5f90f3247e3c39f3fdc1e6f6b78a"
mkdir -p "$DIP_DATA" "$DIP_OUT" logs
pytest -q tests -k "not end_to_end"
python -c "import keisler_2022.runner; print('GNN package OK')"
