#!/usr/bin/env bash
# Imperfect-analyst (E1) experiment: build banks -> train 420 PPO models -> event tests.
# Resumable: finished jobs/tests are skipped. Survives logout when started with setsid/nohup.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/juliana/.conda/envs/tdrl/bin/python}
OUT=${OUT:-/mnt/sda1/juliana/e1_analysts/ppo}
GEN=${GEN:-/mnt/sda1/juliana/e1_analysts/generation}
WORKERS=${WORKERS:-7}
export PYTHONPATH=$PWD PYTHONWARNINGS=ignore
mkdir -p "$OUT"
$PY -m finrl.experiments.timediff_e1_analysts prepare  --out "$OUT" --generation-root "$GEN"
$PY -m finrl.experiments.timediff_e1_analysts train    --out "$OUT" --generation-root "$GEN" --workers "$WORKERS" --threads 2
$PY -m finrl.experiments.timediff_e1_analysts evaluate --out "$OUT" --generation-root "$GEN" --workers "$WORKERS"
echo "ALL DONE $(date -Is)"
