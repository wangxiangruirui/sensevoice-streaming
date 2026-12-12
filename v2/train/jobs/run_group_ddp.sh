#!/bin/bash
# v2 fixed-C group launcher, 4-GPU DDP.
# Added at submission time: train/jobs/run_group.sh launches a single process with
# plain python, which would use only 1 of the 4 allocated A10s and cut the effective
# batch to 32 (v1 used 128). This mirrors ROOT/train/jobs/run_full.sh.
set -uo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
GROUP=${1:?usage: run_group_ddp.sh g1|g2|g3|g4}
INIT=${2:-/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/train/runs/full_v1/best.pt}
case "$GROUP" in
  g1|g2|g3|g4) ;;
  *) echo "unknown group $GROUP" >&2; exit 2 ;;
esac
PORT=$((29620 + $(printf '%d' "${GROUP#g}")))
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
echo "=== START group=$GROUP host=$HOSTN stamp=$STAMP port=$PORT ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv | head -5
torchrun --nproc_per_node=4 --master_port=$PORT train/train_sv_stream.py \
  --config "train/configs/${GROUP}.yaml" \
  --init-weights "$INIT" \
  --run-name "${GROUP}_fixed_c5" \
  --out-dir train/runs \
  --epochs 1 \
  --save-every-steps 500 \
  --log-every-steps 25 \
  2>&1 | stdbuf -oL -eL grep -v "NCCL INFO" | tee "train/logs/${GROUP}_${STAMP}.log"
RC=${PIPESTATUS[0]}
echo "RESULT group=$GROUP rc=$RC stamp=$STAMP"
exit "$RC"