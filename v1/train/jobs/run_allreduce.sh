#!/bin/bash
# 4-GPU manual all-reduce numerical equivalence (instrumented).
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT" || exit 1
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p train/logs train/audit
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
echo "=== allreduce job start $STAMP ==="
torchrun --nproc_per_node=2 --master_port=29571 train/check_allreduce.py 2>&1 \
  | grep -v "NCCL INFO" | tee "train/logs/allreduce_${STAMP}.log"
RC=${PIPESTATUS[0]}
echo "ALLREDUCE_JOB_RESULT rc=$RC stamp=$STAMP"
exit $RC
