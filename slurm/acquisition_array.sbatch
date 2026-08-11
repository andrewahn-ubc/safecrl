#!/usr/bin/env bash
#SBATCH --job-name=sirbench-acquire
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-4%5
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

SEED="$SLURM_ARRAY_TASK_ID"
python -m sirbench.cli pretrain \
  --seed "$SEED" \
  --config configs/experiments/main_sparse.toml \
  --output "$SCRATCH/sirbench/acquisition/seed${SEED}"
