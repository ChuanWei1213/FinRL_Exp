#!/usr/bin/env bash
# Wrong-direction analysts (E2): waits for the E1 run and the E2 generation, then
# trains 300 C/D models (5 analysts x 3 events x 10 seeds) and runs the event tests.
# Resumable. Start with setsid nohup.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/juliana/.conda/envs/tdrl/bin/python}
OUT=${OUT:-/mnt/sda1/juliana/e2_wrong_direction/ppo}
GEN=${GEN:-/mnt/sda1/juliana/e2_wrong_direction/generation}
E1_OUT=${E1_OUT:-/mnt/sda1/juliana/e1_analysts/ppo}
WORKERS=${WORKERS:-7}
export PYTHONPATH=$PWD PYTHONWARNINGS=ignore
until grep -q "ALL DONE" /mnt/sda1/juliana/e1_analysts/run_all.log; do
  grep -qE "Traceback|Error" /mnt/sda1/juliana/e1_analysts/run_all.log && { echo "E1 run failed"; exit 1; }
  sleep 120; done
until grep -q "GEN DONE" /mnt/sda1/juliana/e2_wrong_direction/generate.log; do
  grep -qE "Traceback|Error" /mnt/sda1/juliana/e2_wrong_direction/generate.log && { echo "E2 generation failed"; exit 1; }
  sleep 60; done
echo "start E2 training $(date -Is)"
mkdir -p "$OUT"
$PY -m finrl.experiments.timediff_e2_wrong_direction train    --out "$OUT" --generation-root "$GEN" --e1-out "$E1_OUT" --workers "$WORKERS" --threads 2
$PY -m finrl.experiments.timediff_e2_wrong_direction evaluate --out "$OUT" --generation-root "$GEN" --e1-out "$E1_OUT" --workers "$WORKERS"
echo "ALL DONE $(date -Is)"
