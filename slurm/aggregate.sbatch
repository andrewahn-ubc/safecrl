#!/usr/bin/env bash
#SBATCH --job-name=sirbench-aggregate
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
module purge
module load StdEnv/2023
module load python/3.11
source scripts/narval_runtime.sh
source "$SAFECRL_VENV_PATH/bin/activate"
export MPLBACKEND=Agg
python scripts/validate_results.py --runs-root "$SCRATCH/sirbench/runs" --expected-runs 30
python -m sirbench.cli aggregate --runs-root "$SCRATCH/sirbench/runs" --output "$SCRATCH/sirbench/aggregate" --expected-runs 30
