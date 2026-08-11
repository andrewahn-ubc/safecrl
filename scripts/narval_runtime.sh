#!/usr/bin/env bash

# Keep virtual environments and Python/application caches out of the small
# Narval home quota. This file is sourced by setup_narval.sh and every Slurm
# entry point so they all resolve the same environment path.
if [[ -z "${SCRATCH:-}" ]]; then
  echo "SCRATCH is not set; this helper is intended to run on Narval." >&2
  return 1 2>/dev/null || exit 1
fi

export SAFECRL_RUNTIME_ROOT="${SAFECRL_RUNTIME_ROOT:-$SCRATCH/.safecrl}"
export SAFECRL_VENV_PATH="${SAFECRL_VENV_PATH:-$SAFECRL_RUNTIME_ROOT/venv-py311}"
export XDG_CACHE_HOME="$SAFECRL_RUNTIME_ROOT/cache"
export XDG_DATA_HOME="$SAFECRL_RUNTIME_ROOT/data"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export VIRTUALENV_OVERRIDE_APP_DATA="$SAFECRL_RUNTIME_ROOT/virtualenv-app-data"

mkdir -p \
  "$(dirname "$SAFECRL_VENV_PATH")" \
  "$XDG_CACHE_HOME" \
  "$XDG_DATA_HOME" \
  "$PIP_CACHE_DIR" \
  "$MPLCONFIGDIR" \
  "$VIRTUALENV_OVERRIDE_APP_DATA"
