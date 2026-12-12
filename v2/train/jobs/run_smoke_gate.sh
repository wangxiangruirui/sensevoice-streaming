#!/bin/bash
# v2 container gate before the four formal groups: static contract check, then a
# 3-step real training pass that also exercises the L1/L2 validation path
# (same shape as the validation-path gate inside ROOT/train/jobs/run_full.sh).
set -uo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
INIT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/train/runs/full_v1/best.pt
cd "$ROOT" || exit 1
mkdir -p train/logs train/runs
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
STAMP=$(date +%Y%m%d-%H%M%S)
LG="train/logs/smoke_gate_${STAMP}.log"
{
  echo "=== SMOKE GATE host=$(hostname) stamp=$STAMP ==="
  python -c "import sys,torch;print('py',sys.version.split()[0],'torch',torch.__version__,'cuda',torch.cuda.device_count())"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv | head -3
} 2>&1 | tee "$LG"
python train/smoke_test.py 2>&1 | tee -a "$LG"
S=${PIPESTATUS[0]}
echo "static_smoke_rc=$S" | tee -a "$LG"
[ "$S" -eq 0 ] || { echo "GATE_FAILED static rc=$S"; exit "$S"; }
python train/train_sv_stream.py --config train/configs/g2.yaml \
  --init-weights "$INIT" --run-name smoke_gate --out-dir train/runs \
  --epochs 1 --max-steps 3 --limit-train-utts 200 --limit-val-utts 8 \
  --val-first-epoch --l2-epochs 1 --l2-max-utts 8 \
  --save-every-steps 0 --log-every-steps 1 2>&1 | tee -a "$LG"
RC=${PIPESTATUS[0]}
echo "gate_rc=$RC" | tee -a "$LG"
rm -rf train/runs/smoke_gate
exit "$RC"