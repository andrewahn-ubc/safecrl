#!/usr/bin/env bash
set -euo pipefail

module purge
module load StdEnv/2023
module load python/3.11

VENV_PATH="${VENV_PATH:-$HOME/.virtualenvs/sirbench-py311}"
mkdir -p "$(dirname "$VENV_PATH")"

if [[ ! -d "$VENV_PATH" ]]; then
  virtualenv --no-download "$VENV_PATH"
fi

source "$VENV_PATH/bin/activate"
python -m pip install --no-index --upgrade pip || {
  echo "Alliance wheelhouse did not provide a pip upgrade; using existing pip." >&2
  python -m pip --version
}
python -m pip install --no-index torch
python -m pip install --no-index \
  'numpy>=1.26,<2.0' \
  'gymnasium==0.29.1' \
  'matplotlib>=3.8,<4.0' \
  'pytest>=8,<9'

python -m pip install --no-index --no-deps --no-build-isolation -e .

mkdir -p artifacts/environment
python -m pip freeze | sort > artifacts/environment/narval-freeze.txt
module list 2> artifacts/environment/narval-modules.txt
python -VV > artifacts/environment/python-version.txt 2>&1
python scripts/preflight.py

