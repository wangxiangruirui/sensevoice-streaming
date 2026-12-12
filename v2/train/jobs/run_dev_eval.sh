#!/bin/bash
# Full-dev dev evaluation for the four v2 fixed-C checkpoints at 300/660/960 ms.
# Each group is evaluated with train/configs/gN_eval.yaml, a copy of the training
# config whose init_weights/init_weights_sha256 point at that group's own best.pt.
# (The training configs pin the v1 sha256 guard; reusing them for a trained
#  checkpoint correctly trips the guard -- seen 2026-11-28 01:43.)
set -uo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
cd "$ROOT" || exit 1
mkdir -p train/logs train/evals
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
STAMP=$(date +%Y%m%d-%H%M%S)
echo "=== DEV EVAL START host=$(hostname) stamp=$STAMP ==="
echo "--- preflight: checkpoint sha vs eval-config pin"
for g in g1 g2 g3 g4; do
  ck="train/runs/${g}_fixed_c5/best.pt"
  cfg="train/configs/${g}_eval.yaml"
  [ -s "$ck" ] || { echo "MISSING checkpoint $ck"; exit 3; }
  [ -f "$cfg" ] || { echo "MISSING config $cfg"; exit 3; }
  want=$(grep -E "^init_weights_sha256:" "$cfg" | awk '{print $2}')
  have=$(sha256sum "$ck" | awk '{print $1}')
  if [ "$want" != "$have" ]; then
    echo "SHA MISMATCH $g want=$want have=$have"; exit 4
  fi
  echo "  $g ok sha=$have"
done

run_eval() {
  local g="$1" dev="$2" rc=0
  echo "--- eval $g on GPU $dev at $(date -Is)"
  CUDA_VISIBLE_DEVICES="$dev" python train/train_sv_stream.py \
    --config "train/configs/${g}_eval.yaml" \
    --init-weights "train/runs/${g}_fixed_c5/best.pt" \
    --run-name "dev_eval_${g}" --out-dir train/evals \
    --epochs 1 --max-steps 1 --limit-train-utts 8 --lr 0 \
    --limit-val-utts 8 --val-tiers 5,11,16 --l2-epochs 1 --l2-max-utts 0 \
    --save-every-steps 0 --log-every-steps 1 \
    > "train/logs/deveval_${g}_${STAMP}.log" 2>&1 || rc=$?
  echo "--- eval $g done rc=$rc at $(date -Is)"
  return "$rc"
}

run_eval g1 0 & p1=$!
run_eval g2 1 & p2=$!
run_eval g3 2 & p3=$!
run_eval g4 3 & p4=$!
wait $p1; r1=$?
wait $p2; r2=$?
wait $p3; r3=$?
wait $p4; r4=$?
echo "DEV_EVAL_RESULT stamp=$STAMP g1=$r1 g2=$r2 g3=$r3 g4=$r4"
echo "=== DEV EVAL END $(date -Is) ==="