#!/usr/bin/env bash
# lambda=1.0 E0: top up paths -> banks -> 120 PPO models -> event tests. Resumable.
# Half resources: 4 workers x 2 threads (original: 8 x 2), one GPU for generation.
set -euo pipefail
cd "$(dirname "$0")/../.."
here=experiments/timediff_e0_lambda1_20261228
PY=${PY:-/home/juliana/.conda/envs/tdrl/bin/python}
export TIMEDIFF_FINRL_ROOT=${TIMEDIFF_FINRL_ROOT:-/mnt/sda1/juliana}
export TIMEDIFF_ROOT=${TIMEDIFF_ROOT:-/mnt/sda1/juliana/TimeDiff_e1}
export PYTHONPATH=$PWD PYTHONWARNINGS=ignore
base=$TIMEDIFF_FINRL_ROOT/e0_lambda1
W=${WORKERS:-4}
[[ -e $base/generation/f0/top_up.json ]] || CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 nice -n 5 "$PY" $here/top_up.py --generation "$base/generation/f0"
"$PY" $here/prepare_banks.py --out "$base/ppo" --generation-root "$base/generation"
"$PY" $here/run_ppo.py train    --out "$base/ppo" --generation-root "$base/generation" --workers "$W"
"$PY" $here/run_ppo.py evaluate --out "$base/ppo" --generation-root "$base/generation" --workers "$W"
echo "ALL DONE $(date -Is)"
