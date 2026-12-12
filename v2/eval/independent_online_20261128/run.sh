#!/bin/bash
set -euo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
OUT="$ROOT/eval/independent_online_20261128"
CK="$ROOT/train/runs/dynamic_selected/best.pt"
cd "$ROOT"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
PIN=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint_sha256"])' "$OUT/pin.json")
python "$OUT/evaluate_online.py" --root "$ROOT" --checkpoint "$CK" --sha256 "$PIN" --tier-ms 300 --subset test-clean --out "$OUT/smoke" --batch-size 24 --smoke > "$OUT/smoke.log" 2>&1
printf 'SMOKE_OK %s\n' "$(date -Is)"
pids=()
i=0
for tier in 300 360 660 960; do
  for subset in test-clean test-other; do
    CUDA_VISIBLE_DEVICES="$i" python "$OUT/evaluate_online.py" --root "$ROOT" --checkpoint "$CK" --sha256 "$PIN" --tier-ms "$tier" --subset "$subset" --out "$OUT/${tier}_${subset}" --batch-size 24 > "$OUT/${tier}_${subset}.log" 2>&1 &
    pids+=("$!")
    i=$((i+1))
  done
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
printf 'ONLINE_EVALUATION_EXIT %s %s\n' "$failed" "$(date -Is)"
exit "$failed"
