#!/bin/bash
# Run one v2 fixed-C group. Lead submits this through vc after reviewing the command.
set -euo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
GROUP=${1:?usage: run_group.sh g1|g2|g3|g4 [init_weights]}
INIT=${2:-/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/train/runs/full_v1/best.pt}
cd "$ROOT"
case "$GROUP" in g1|g2|g3|g4) ;; *) echo "unknown group $GROUP" >&2; exit 2 ;; esac
mkdir -p train/logs train/runs
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} TOKENIZERS_PARALLELISM=false
STAMP=$(date +%Y%m%d-%H%M%S)
python train/train_sv_stream.py --config "train/configs/${GROUP}.yaml" \
  --init-weights "$INIT" --run-name "${GROUP}_fixed_c5" --out-dir train/runs \
  --epochs 1 --save-every-steps 500 --log-every-steps 25 \
  2>&1 | tee "train/logs/${GROUP}_${STAMP}.log"
