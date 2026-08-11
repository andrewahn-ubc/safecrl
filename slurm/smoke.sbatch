#!/usr/bin/env bash
#SBATCH --job-name=sirbench-smoke
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
module purge
module load StdEnv/2023
module load python/3.11
source scripts/narval_runtime.sh
source "$SAFECRL_VENV_PATH/bin/activate"
export MPLBACKEND=Agg
pytest -q
python scripts/smoke_all.py
