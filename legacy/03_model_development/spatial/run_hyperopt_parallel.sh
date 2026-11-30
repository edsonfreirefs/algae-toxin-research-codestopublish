#!/usr/bin/env bash
# Run all spatial hyperopt jobs in parallel (resumable: re-run to continue).
# Usage: bash 03_model_development/spatial/run_hyperopt_parallel.sh [n_parallel]
# Each job uses spatial -> n_jobs threads; keep n_parallel * n_jobs <= free cores.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
N_PAR="${1:-3}"
PY="${PYTHON:-python}"
LOG_DIR="$HERE/../../00_models/spatial/logs"
mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
"$PY" "$HERE/01_hyperopt.py" --list | xargs -P "$N_PAR" -L 1 bash -c \
  '"$0" "'"$HERE"'/01_hyperopt.py" "$@" > "'"$LOG_DIR"'/hyperopt_$1_$2_$3_$4.log" 2>&1 && echo "done $*"' "$PY"
echo "all hyperopt jobs finished"
