#!/bin/bash
# 4-GPU stability check on a HEALTHY node (submit with --exclude d6-hpc-gpu-038):
#   5,000 utterances from train-clean-100, 1 FULL epoch, fixed 660 ms tier,
#   expected ~0.5 step/s, ~11 GB peak, full-epoch wall time reported.
# Also dumps the exact 300 dev-clean ids used by the pilot evaluation for D.
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT" || exit 1
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p train/logs train/runs
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

echo "=== 4-GPU stability job $STAMP host=$(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv | head -5

echo "=== dump pilot dev-clean 300 ids (for D) ==="
python train/dump_dev_utts.py --run-name pilot1g_5k_lr1e4 --max-utts 300 2>&1 \
  | tee "train/logs/dev_utts_${STAMP}.log"
DUMP_RC=${PIPESTATUS[0]}
echo "=== dev-utt dump rc=$DUMP_RC ==="

echo "=== 4-GPU 5k x 1 epoch (fixed 660ms) ==="
START=$(date +%s)
torchrun --nproc_per_node=4 --master_port=29601 train/train_sv_stream.py \
  --config train/sv_config.yaml --run-name pilot4g_5k_lr1e4 --out-dir train/runs \
  --train-subsets train-clean-100 --tier-frames 11 --val-tiers 11 \
  --epochs 1 --lr 1e-4 --warmup-steps 50 --grad-accum 1 \
  --limit-train-utts 5000 --limit-val-utts 300 --save-every-steps 0 \
  --log-every-steps 25 2>&1 | stdbuf -oL -eL grep -v "NCCL INFO" \
  | tee "train/logs/pilot4g_${STAMP}.log"
RC=${PIPESTATUS[0]}
END=$(date +%s)
echo "=== 4gpu rc=$RC full_epoch_wall_s=$((END-START)) ==="
ls -la train/runs/pilot4g_5k_lr1e4/ 2>&1 | head -6
echo "PILOT4G_RESULT rc=$RC wall_s=$((END-START)) dump_rc=$DUMP_RC stamp=$STAMP"
exit $RC
