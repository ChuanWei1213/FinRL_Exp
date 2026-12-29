#!/usr/bin/env bash
# Same arguments as experiments/etf10_ijr/run/probe_lambda1.sh; only the interpreter and paths differ.
set -euo pipefail
R=/mnt/sda1/juliana/etf10; cd "$R/TimeDiff"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
nice -n 5 /home/juliana/.conda/envs/tdrl/bin/python -u -B dow10_cond_experiment.py train --data "$R/prices_etf10.csv" \
  --out "$R/lambda_1p0/train" --target-start 2005-01-01 \
  --train-end 2017-12-31 --val-end 2018-12-31 --scaler-start 2005-01-01 \
  --ar-steps 500 --steps 10000 --eval-every 250 --val-batches 100000 \
  --batch-size 32 --channels 64 --lambda-condition 1.0 --seed 0 --device cuda:0 --no-progress
echo "TRAIN DONE $(date -Is)"
