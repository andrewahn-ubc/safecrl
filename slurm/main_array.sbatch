#!/usr/bin/env bash
#SBATCH --job-name=sirbench-main
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-29%10
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --signal=B:USR1@120

set -euo pipefail
module purge
module load StdEnv/2023
module load python/3.11
source scripts/narval_runtime.sh
source "$SAFECRL_VENV_PATH/bin/activate"

export MPLBACKEND=Agg
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

python -m sirbench.cli run-manifest \
  --manifest configs/manifests/main.csv \
  --index "$SLURM_ARRAY_TASK_ID" \
  --resume
