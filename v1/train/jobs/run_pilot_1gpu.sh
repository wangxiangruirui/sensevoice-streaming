#!/bin/bash
# Single-GPU pilot (no NCCL): 5k utterances from train-clean-100, 2 epochs,
# fixed 660 ms tier. Gate: dev-clean@660ms WER < 40% (zero-shot 67.79%).
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT" || exit 1
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p train/logs train/runs
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export C_TRACE_TIMEOUT=600

echo "=== 1-GPU pilot $STAMP ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv | head -2
python train/train_sv_stream.py \
  --config train/sv_config.yaml --run-name pilot1g_5k_lr1e4 --out-dir train/runs \
  --train-subsets train-clean-100 --tier-frames 11 --val-tiers 11 \
  --epochs 2 --lr 1e-4 --warmup-steps 100 --grad-accum 1 \
  --limit-train-utts 5000 --limit-val-utts 300 --save-every-steps 300 \
  2>&1 | tee "train/logs/pilot1g_${STAMP}.log"
RC=${PIPESTATUS[0]}
echo "=== 1gpu pilot rc=$RC ==="
ls -la train/runs/pilot1g_5k_lr1e4/ 2>&1 | head -8
echo "PILOT1G_RESULT rc=$RC stamp=$STAMP"
exit $RC
