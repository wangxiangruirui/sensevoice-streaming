#!/bin/bash
# One job: syntax check -> 4-GPU 3-step debug (staged rank prints) -> real pilot.
# Pilot gate (lead): train-clean-100, 1-2 epochs, fixed 660 ms tier,
# dev-clean@660ms WER < 40% (zero-shot 67.79%).
# Usage: bash run_pilot.sh <lr> <run_name> <epochs>
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT" || exit 1
LR=${1:-1e-4}
NAME=${2:-pilot_lr1e4}
EP=${3:-1}
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p train/logs train/runs
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

echo "=== pilot job $STAMP run=$NAME lr=$LR epochs=$EP ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

echo "=== syntax check ==="
python -m py_compile train/train_sv_stream.py train/sv_stream_lib.py || { echo "PY_COMPILE_FAILED"; exit 3; }
echo "PY_COMPILE_OK"

echo "=== 4-GPU DEBUG (3 steps, 500 utts) ==="
torchrun --nproc_per_node=4 --master_port=29581 train/train_sv_stream.py \
  --config train/sv_config.yaml --run-name dbg4 \
  --train-subsets train-clean-100 --tier-frames 11 --val-tiers 11 \
  --epochs 1 --max-steps 3 --limit-train-utts 500 --limit-val-utts 4 \
  --lr "$LR" --warmup-steps 20 --grad-accum 1 --save-every-steps 0 \
  --log-every-steps 1 2>&1 | stdbuf -oL -eL grep -v "NCCL INFO" | tee "train/logs/dbg4_${STAMP}.log"
DBG=${PIPESTATUS[0]}
echo "=== debug rc=$DBG ==="
if [ "$DBG" -ne 0 ]; then echo "DEBUG_FAILED rc=$DBG"; exit "$DBG"; fi

echo "=== PILOT: train-clean-100, tier 660ms, ${EP} epoch ==="
torchrun --nproc_per_node=4 --master_port=29582 train/train_sv_stream.py \
  --config train/sv_config.yaml --run-name "$NAME" --out-dir train/runs \
  --train-subsets train-clean-100 --tier-frames 11 --val-tiers 11 \
  --epochs "$EP" --lr "$LR" --warmup-steps 200 --grad-accum 1 \
  --limit-val-utts 300 --save-every-steps 300 \
  2>&1 | stdbuf -oL -eL grep -v "NCCL INFO" | tee "train/logs/${NAME}_${STAMP}.log"
RC=${PIPESTATUS[0]}
echo "=== pilot rc=$RC ==="
echo "=== checkpoints ==="
ls -la "train/runs/$NAME/" 2>&1 | head -12
echo "PILOT_RESULT run=$NAME lr=$LR rc=$RC stamp=$STAMP"
exit $RC
