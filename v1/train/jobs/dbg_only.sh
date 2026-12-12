#!/bin/bash
cd /hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream || exit 1
export PYTHONUNBUFFERED=1
export C_TRACE_TIMEOUT=180
mkdir -p train/logs train/runs
torchrun --nproc_per_node=4 --master_port=29591 train/train_sv_stream.py \
  --config train/sv_config.yaml --run-name dbg5 \
  --train-subsets train-clean-100 --tier-frames 11 --val-tiers 11 \
  --epochs 1 --max-steps 3 --limit-train-utts 500 --limit-val-utts 4 \
  --lr 1e-4 --warmup-steps 20 --grad-accum 1 --save-every-steps 0 \
  --log-every-steps 1 2>&1 | stdbuf -oL -eL grep -v "NCCL INFO" | tee train/logs/dbg5.log
echo "DBG5_RC=${PIPESTATUS[0]}"