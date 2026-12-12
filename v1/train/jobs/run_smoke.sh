#!/bin/bash
# Small-sample acceptance job: parameter/gradient audit + 3-tier / tail / resume smoke.
# Submitted on the Guizhou HPC with:
#   vc submit -p pdgpu-a10 -j c-smoke -n 1 -c 8 -m 32G -g 1 \
#     -i docker.v2.aispeech.com/sjtu/sjtu_yukai-xiangrui.wang-sensevoice:torch2.11.0-cu128 \
#     --cmd 'bash /hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/train/jobs/run_smoke.sh' -pj none
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT" || exit 1
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p train/logs train/audit train/smoke
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

echo "=== job start $STAMP host=$(hostname) ==="
echo "=== nvidia-smi ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv || true
echo "=== versions ==="
python -c "import sys,torch,funasr;print('python',sys.version.split()[0]);print('torch',torch.__version__,'cuda',torch.cuda.is_available());print('funasr',funasr.__version__)" || exit 2

echo "=== FRONTEND PROBE ==="
python train/probe_frontend2.py 2>&1 | tee "train/logs/frontend_${STAMP}.log"
echo "=== AUDIT ==="
python train/audit_params_grads.py --config train/sv_config.yaml 2>&1 | tee "train/logs/audit_${STAMP}.log"
AUDIT_RC=${PIPESTATUS[0]}
echo "=== audit rc=$AUDIT_RC ==="

echo "=== TRAINER DRY RUN (entry point end-to-end, 2 steps + 8-utt validation) ==="
python train/train_sv_stream.py --config train/sv_config.yaml --run-name smoke_dryrun --out-dir train/runs --epochs 1 --dry-run --limit-train-utts 32 --limit-val-utts 8 2>&1 | tee "train/logs/trainer_dryrun_${STAMP}.log"
DRYRUN_RC=${PIPESTATUS[0]}
echo "=== trainer dry-run rc=$DRYRUN_RC ==="
echo "=== SMOKE ==="
python train/smoke_test.py --config train/sv_config.yaml 2>&1 | tee "train/logs/smoke_${STAMP}.log"
SMOKE_RC=${PIPESTATUS[0]}
echo "=== smoke rc=$SMOKE_RC ==="

echo "SMOKE_JOB_RESULT audit_rc=$AUDIT_RC trainer_rc=$DRYRUN_RC smoke_rc=$SMOKE_RC stamp=$STAMP"
exit $SMOKE_RC


