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
source "$HOME/.virtualenvs/sirbench-py311/bin/activate"
export MPLBACKEND=Agg
pytest -q
python scripts/smoke_all.py

