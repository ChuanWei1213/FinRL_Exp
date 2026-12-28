#!/usr/bin/env bash
# Wrong-direction analysts (E2): waits for the E1 run and the E2 generation, then
# trains 300 C/D models (5 analysts x 3 events x 10 seeds) and runs the event tests.
# Resumable. Start with setsid nohup.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/opt/anaconda3/envs/finrl_exp/bin/python}
EXPERIMENT_ROOT=$("$PY" -m finrl.experiments.timediff_paths)
OUT=${OUT:-$EXPERIMENT_ROOT/e2_wrong_direction/ppo}
GEN=${GEN:-$EXPERIMENT_ROOT/e2_wrong_direction/generation}
E1_OUT=${E1_OUT:-$EXPERIMENT_ROOT/e1_analysts/ppo}
E1_LOG=${E1_LOG:-$(dirname "$E1_OUT")/run_all.log}
GEN_LOG=${GEN_LOG:-$(dirname "$GEN")/generate.log}
WORKERS=${WORKERS:-7}
export PYTHONPATH=$PWD PYTHONWARNINGS=ignore
until grep -q "ALL DONE" "$E1_LOG"; do
  grep -qE "Traceback|Error" "$E1_LOG" && { echo "E1 run failed"; exit 1; }
  sleep 120; done
until grep -q "GEN DONE" "$GEN_LOG"; do
  grep -qE "Traceback|Error" "$GEN_LOG" && { echo "E2 generation failed"; exit 1; }
  sleep 60; done
echo "start E2 training $(date -Is)"
mkdir -p "$OUT"
"$PY" -m finrl.experiments.timediff_e2_wrong_direction train    --out "$OUT" --generation-root "$GEN" --e1-out "$E1_OUT" --workers "$WORKERS" --threads 2
"$PY" -m finrl.experiments.timediff_e2_wrong_direction evaluate --out "$OUT" --generation-root "$GEN" --e1-out "$E1_OUT" --workers "$WORKERS"
echo "ALL DONE $(date -Is)"
