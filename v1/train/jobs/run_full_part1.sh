#!/bin/bash
# FULL_PLAN part 1: epochs 1-6 of the 12-epoch full run.
# MUST run on a healthy node: submit with --exclude d6-hpc-gpu-038.
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT" || exit 1
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p train/logs train/runs
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

HOSTN=$(hostname)
case "$HOSTN" in
  *d6-hpc-gpu-038*) echo "ABORT: d6-hpc-gpu-038 multi-GPU NCCL is broken; resubmit with --exclude d6-hpc-gpu-038"; exit 9 ;;
esac
echo "=== FULL_PLAN part1 (epochs 1-6) $STAMP host=$HOSTN ==="

torchrun --nproc_per_node=4 --master_port=29611 train/train_sv_stream.py \
  --config train/sv_config.yaml --run-name full_v1 --out-dir train/runs \
  --epochs 12 --stop-after-epoch 6 --lr 1e-4 --warmup-steps 1000 \
  --save-every-steps 500 --log-every-steps 25 \
  2>&1 | stdbuf -oL -eL grep -v "NCCL INFO" | tee "train/logs/full_p1_${STAMP}.log"
RC=${PIPESTATUS[0]}
echo "=== part1 rc=$RC ==="
ls -la train/runs/full_v1/ 2>&1 | head -10
echo "FULL_P1_RESULT rc=$RC stamp=$STAMP"
exit $RC
