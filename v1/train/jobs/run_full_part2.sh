#!/bin/bash
# FULL_PLAN part 2: resume full_v1 and finish epochs 7-12.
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
echo "=== FULL_PLAN part2 (epochs 7-12, resume) $STAMP host=$HOSTN ==="

torchrun --nproc_per_node=4 --master_port=29612 train/train_sv_stream.py \
  --config train/sv_config.yaml --run-name full_v1 --out-dir train/runs \
  --resume train/runs/full_v1/last.pt \
  --epochs 12 --lr 1e-4 --warmup-steps 1000 \
  --save-every-steps 500 --log-every-steps 25 \
  2>&1 | stdbuf -oL -eL grep -v "NCCL INFO" | tee "train/logs/full_p2_${STAMP}.log"
RC=${PIPESTATUS[0]}
echo "=== part2 rc=$RC ==="
ls -la train/runs/full_v1/ 2>&1 | head -10
echo "FULL_P2_RESULT rc=$RC stamp=$STAMP"
exit $RC
