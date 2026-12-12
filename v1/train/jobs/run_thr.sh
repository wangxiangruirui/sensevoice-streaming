#!/bin/bash
# 4-GPU real-config throughput (40 steps) then 1-GPU run with step-ckpt cadence.
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT" || exit 1
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p train/logs train/runs
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
echo "=== job start $STAMP host=$(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

echo "=== 4-GPU THROUGHPUT (real config, 40 steps) ==="
torchrun --nproc_per_node=4 --master_port=29572 train/train_sv_stream.py \
  --config train/sv_config.yaml --run-name thr4gpu --out-dir train/runs \
  --epochs 1 --max-steps 40 --limit-train-utts 6000 --limit-val-utts 8 \
  --save-every-steps 0 2>&1 | grep -v "NCCL INFO" | tee "train/logs/thr4_${STAMP}.log"
T4_RC=${PIPESTATUS[0]}
echo "=== thr4 rc=$T4_RC ==="

echo "=== 1-GPU THROUGHPUT + STEP CKPT CADENCE (every 3 steps) ==="
python train/train_sv_stream.py --config train/sv_config.yaml \
  --run-name thr1gpu_ckpt --out-dir train/runs \
  --epochs 1 --max-steps 12 --limit-train-utts 400 --limit-val-utts 8 \
  --save-every-steps 3 2>&1 | tee "train/logs/thr1_${STAMP}.log"
T1_RC=${PIPESTATUS[0]}
echo "=== thr1 rc=$T1_RC ==="
echo "=== checkpoint files left on disk ==="
ls -la train/runs/thr1gpu_ckpt/ 2>&1 | head -12
echo "THR_RESULT thr4=$T4_RC thr1=$T1_RC stamp=$STAMP"
