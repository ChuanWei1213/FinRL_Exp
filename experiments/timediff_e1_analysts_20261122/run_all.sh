#!/usr/bin/env bash
# Imperfect-analyst (E1) experiment: build banks -> train 420 PPO models -> event tests.
# Resumable: finished jobs/tests are skipped. Survives logout when started with setsid/nohup.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/opt/anaconda3/envs/finrl_exp/bin/python}
EXPERIMENT_ROOT=$("$PY" -m finrl.experiments.timediff_paths)
OUT=${OUT:-$EXPERIMENT_ROOT/e1_analysts/ppo}
GEN=${GEN:-$EXPERIMENT_ROOT/e1_analysts/generation}
WORKERS=${WORKERS:-7}
export PYTHONPATH=$PWD PYTHONWARNINGS=ignore
mkdir -p "$OUT"
"$PY" -m finrl.experiments.timediff_e1_analysts prepare  --out "$OUT" --generation-root "$GEN"
"$PY" -m finrl.experiments.timediff_e1_analysts train    --out "$OUT" --generation-root "$GEN" --workers "$WORKERS" --threads 2
"$PY" -m finrl.experiments.timediff_e1_analysts evaluate --out "$OUT" --generation-root "$GEN" --workers "$WORKERS"
echo "ALL DONE $(date -Is)"
