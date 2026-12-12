#!/bin/bash
# SINGLE-JOB full training: 12 epochs, 281,241 utterances, all tiers, 4x A10.
# Must run on a healthy node: submit with --exclude d6-hpc-gpu-038 (hostname guard below).
#
#   vc submit -p pdgpu-a10 -j c-full -n 1 -c 32 -m 128G -g 4 \
#     --exclude d6-hpc-gpu-038 -i <image> \
#     --cmd 'bash .../train/jobs/run_full.sh' -pj none
#
# Resume after a kill:  bash run_full.sh <path/to/last.pt>
#
# Validation: L1 (400 utts/subset x 3 tiers) every epoch; L2 (full dev-clean
# 2703 + dev-other 2864 x 3 tiers) at epochs 4/8/12 and at the end. best.pt is
# selected on the L2 six-cell mean WER only.
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT" || exit 1
RESUME=${1:-}
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p train/logs train/runs
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

HOSTN=$(hostname)
case "$HOSTN" in
  *d6-hpc-gpu-038*) echo "ABORT: d6-hpc-gpu-038 multi-GPU NCCL is broken; resubmit with --exclude d6-hpc-gpu-038"; exit 9 ;;
esac
echo "=== FULL RUN 12 epochs $STAMP host=$HOSTN resume='${RESUME}' ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv | head -5

# ---- gate: exercise the L1+L2 validation code path on a tiny run first ----
echo "=== validation-path smoke (1 GPU, 5 steps, L1=20 + L2=20) ==="
python train/train_sv_stream.py --config train/sv_config.yaml \
  --run-name smoke_valpath --out-dir train/runs --epochs 1 --max-steps 5 \
  --limit-train-utts 200 --limit-val-utts 20 --l2-epochs 1 --l2-max-utts 20 \
  --save-every-steps 0 --log-every-steps 5 2>&1 | tee "train/logs/smoke_valpath_${STAMP}.log"
GATE=${PIPESTATUS[0]}
echo "=== validation smoke rc=$GATE ==="
rm -rf train/runs/smoke_valpath
if [ "$GATE" -ne 0 ]; then echo "GATE_FAILED rc=$GATE"; exit "$GATE"; fi

# ---- main run ----
RESUME_ARGS=""
if [ -n "$RESUME" ]; then RESUME_ARGS="--resume $RESUME"; fi
START=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29621 train/train_sv_stream.py \
  --config train/sv_config.yaml --run-name full_v1 --out-dir train/runs \
  --epochs 12 --lr 1e-4 --warmup-steps 1000 \
  --save-every-steps 500 --log-every-steps 25 $RESUME_ARGS \
  2>&1 | stdbuf -oL -eL grep -v "NCCL INFO" | tee "train/logs/full_${STAMP}.log"
RC=${PIPESTATUS[0]}
END=$(date +%s)
echo "=== full run rc=$RC wall_s=$((END-START)) ==="
ls -la train/runs/full_v1/ 2>&1 | head -12
echo "FULL_RESULT rc=$RC wall_s=$((END-START)) stamp=$STAMP"
exit $RC
