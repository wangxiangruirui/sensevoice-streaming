#!/bin/bash
# Run all four v2 fixed-C groups inside ONE 8-GPU job (two waves of two groups).
# Why: pdgpu-a10 is whole-node bin-packed. A 4-GPU pod never fills a freed node,
# so it is starved behind 8/16-GPU jobs (6h+ with zero progress on 2026-11-27).
# Each group still gets exactly 4 GPUs, batch_size 8/GPU, grad_accum 4 ->
# effective batch 128, identical to v1. Only the allocation unit changed.
set -uo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
INIT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/train/runs/full_v1/best.pt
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
echo "=== ALL-IN-ONE START host=$HOSTN stamp=$STAMP ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv | head -9
free -g | head -2

run_group() {
  local g="$1" devs="$2" port="$3" rc=0
  echo "--- launch $g gpus=$devs port=$port at $(date -Is)"
  CUDA_VISIBLE_DEVICES="$devs" torchrun --nproc_per_node=4 --master_port="$port" \
    train/train_sv_stream.py \
    --config "train/configs/${g}.yaml" \
    --init-weights "$INIT" \
    --run-name "${g}_fixed_c5" \
    --out-dir train/runs \
    --epochs 1 \
    --save-every-steps 500 \
    --log-every-steps 25 \
    > "train/logs/${g}_${STAMP}.log" 2>&1 || rc=$?
  echo "--- finished $g rc=$rc at $(date -Is)"
  return "$rc"
}

echo "=== WAVE 1: g1 + g2 ==="
run_group g1 0,1,2,3 29621 & p1=$!
run_group g2 4,5,6,7 29622 & p2=$!
wait $p1; r1=$?
wait $p2; r2=$?
echo "=== WAVE 1 DONE rc_g1=$r1 rc_g2=$r2 ==="

echo "=== WAVE 2: g3 + g4 ==="
run_group g3 0,1,2,3 29623 & p3=$!
run_group g4 4,5,6,7 29624 & p4=$!
wait $p3; r3=$?
wait $p4; r4=$?
echo "=== WAVE 2 DONE rc_g3=$r3 rc_g4=$r4 ==="

echo "ALL_RESULT stamp=$STAMP g1=$r1 g2=$r2 g3=$r3 g4=$r4 host=$HOSTN"
ls -la train/runs 2>&1 | head -12
echo "=== ALL-IN-ONE END $(date -Is) ==="