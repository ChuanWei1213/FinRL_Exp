#!/usr/bin/env bash
# Resumable. Half resources: 4 workers x 2 threads.
set -euo pipefail
export TIMEDIFF_FINRL_ROOT=/mnt/sda1/juliana/etf10 TIMEDIFF_ROOT=/mnt/sda1/juliana/etf10/TimeDiff PYTHONPATH=/mnt/sda1/juliana/etf10/FinRL_Exp PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=
cd /mnt/sda1/juliana/etf10/FinRL_Exp
nice -n 5 /home/juliana/.conda/envs/tdrl/bin/python -u /mnt/sda1/juliana/etf10/run_ppo.py "$@"
echo "ALL DONE $(date -Is)"
