#!/usr/bin/env bash
#SBATCH --job-name=sirbench-upper
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-17%6
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --signal=B:USR1@120

set -euo pipefail
module purge
module load StdEnv/2023
module load python/3.11
source scripts/narval_runtime.sh
source "$SAFECRL_VENV_PATH/bin/activate"
export MPLBACKEND=Agg
python -m sirbench.cli run-manifest --manifest configs/manifests/upper_bounds.csv --index "$SLURM_ARRAY_TASK_ID" --resume
