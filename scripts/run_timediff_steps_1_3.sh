#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/opt/anaconda3/envs/finrl_exp/bin/python}
EXPERIMENT_ROOT=$("$PY" -m finrl.experiments.timediff_paths)
pilot_out="$EXPERIMENT_ROOT/steps1_3_20261115"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TMPDIR="$PWD/results/timediff_runtime_tmp"
mkdir -p "$TMPDIR" "$pilot_out"
exec >> "$pilot_out/master.log" 2>&1
"$PY" -u scripts/verify_timediff_resume.py --out "$pilot_out"
exec "$PY" -u -m finrl.experiments.timediff_scenario_pilot run --out "$pilot_out" --workers 2 --resume
