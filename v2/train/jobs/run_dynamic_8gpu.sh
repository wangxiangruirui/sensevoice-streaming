#!/bin/bash
# Stage 2: dynamic-chunk full-parameter fine-tuning from the selected G3 checkpoint.
# One 8-GPU allocation, batch_size 8/GPU x grad_accum 2 x 8 GPUs = effective batch 128.
set -uo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
cd "$ROOT" || exit 1
mkdir -p train/logs train/runs
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
HOSTN=$(hostname)
case "$HOSTN" in
  *d6-hpc-gpu-038*) echo "ABORT: d6-hpc-gpu-038 multi-GPU NCCL is broken"; exit 9 ;;
esac
STAMP=$(date +%Y%m%d-%H%M%S)
echo "=== STAGE2 DYNAMIC START host=$HOSTN stamp=$STAMP ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv | head -9
torchrun --nproc_per_node=8 --master_port=29750 train/train_sv_stream.py \
  --config train/configs/g3_eval.yaml \
  --init-weights train/runs/g3_fixed_c5/best.pt \
  --run-name dynamic_selected --out-dir train/runs \
  --epochs 12 \
  --tier-frames 5,6,7,8,9,10,11,12,13,14,15,16 \
  --grad-accum 2 \
  --save-every-steps 500 \
  --log-every-steps 25 \
  2>&1 | stdbuf -oL -eL grep -v "NCCL INFO" | tee "train/logs/dynamic_${STAMP}.log"
RC=${PIPESTATUS[0]}
echo "STAGE2_RESULT rc=$RC stamp=$STAMP"
ls -la train/runs/dynamic_selected 2>&1 | head -8
echo "=== STAGE2 END $(date -Is) ==="
exit "$RC"