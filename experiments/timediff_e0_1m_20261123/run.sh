#!/usr/bin/env bash
# E0 trained to ~1M steps (124 updates): 120 models (3 events x R/H/C/D x seeds 1..10).
# Resumable: finished jobs are skipped. Start with setsid nohup.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/opt/anaconda3/envs/finrl_exp/bin/python}
EXPERIMENT_ROOT=$("$PY" -m finrl.experiments.timediff_paths)
OUT=${OUT:-$EXPERIMENT_ROOT/e0_1m/ppo}
GEN=${GEN:-$EXPERIMENT_ROOT/e1_analysts/generation}
WORKERS=${WORKERS:-7}
export PYTHONPATH=$PWD PYTHONWARNINGS=ignore
mkdir -p "$OUT"
"$PY" -m finrl.experiments.timediff_e0_long --out "$OUT" --generation-root "$GEN" --workers "$WORKERS" --threads 2
echo "ALL DONE $(date -Is)"
