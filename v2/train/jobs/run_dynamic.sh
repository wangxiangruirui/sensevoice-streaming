#!/bin/bash
# Dynamic stage launcher. It resumes only from the selected v2 group checkpoint.
set -euo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
CFG=${1:?usage: run_dynamic.sh train/configs/g2.yaml selected_best.pt}
INIT=${2:?selected fixed-C checkpoint required}
cd "$ROOT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} TOKENIZERS_PARALLELISM=false
STAMP=$(date +%Y%m%d-%H%M%S)
python train/train_sv_stream.py --config "$CFG" --init-weights "$INIT" \
  --run-name dynamic_selected --out-dir train/runs --epochs 12 \
  --tier-frames 5,6,7,8,9,10,11,12,13,14,15,16 \
  --save-every-steps 500 --log-every-steps 25 \
  2>&1 | tee "train/logs/dynamic_${STAMP}.log"
