#!/bin/bash
# Follow-up job for full-training readiness (lead requirements 1-2):
#   A) Agent A alignment sample through C's training path (features/targets/loss)
#   B) 4-GPU manual all-reduce numerical equivalence
#   C) 4-GPU real-config throughput + peak memory (40 steps)
#   D) 1-GPU throughput + step-checkpoint cadence/pruning (12 steps, every 3)
# Submitted with 4 GPUs:
#   vc submit -p pdgpu-a10 -j c-followup -n 1 -c 32 -m 128G -g 4 \
#     -i docker.v2.aispeech.com/sjtu/sjtu_yukai-xiangrui.wang-sensevoice:torch2.11.0-cu128 \
#     --cmd 'bash /hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/train/jobs/run_followup.sh' -pj none
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT" || exit 1
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p train/logs train/runs train/audit
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

echo "=== job start $STAMP host=$(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv || true
python -c "import sys,torch,funasr;print('python',sys.version.split()[0]);print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.device_count());print('funasr',funasr.__version__)" || exit 2

echo "=== A ALIGN CHECK (A features + A targets + C loss) ==="
python train/check_a_align.py 2>&1 | tee "train/logs/a_align_${STAMP}.log"
A_RC=${PIPESTATUS[0]}
echo "=== a-align rc=$A_RC ==="

echo "=== 4-GPU ALLREDUCE EQUIVALENCE ==="
torchrun --nproc_per_node=4 --master_port=29571 train/check_allreduce.py 2>&1 | tee "train/logs/allreduce_${STAMP}.log"
DDP_RC=${PIPESTATUS[0]}
echo "=== allreduce rc=$DDP_RC ==="

echo "=== 4-GPU THROUGHPUT (real config, 40 steps) ==="
torchrun --nproc_per_node=4 --master_port=29572 train/train_sv_stream.py \
  --config train/sv_config.yaml --run-name thr4gpu --out-dir train/runs \
  --epochs 1 --max-steps 40 --limit-train-utts 6000 --limit-val-utts 8 \
  --save-every-steps 0 2>&1 | tee "train/logs/thr4_${STAMP}.log"
T4_RC=${PIPESTATUS[0]}
echo "=== thr4 rc=$T4_RC ==="

echo "=== 1-GPU THROUGHPUT + STEP CKPT CADENCE (every 3 steps) ==="
python train/train_sv_stream.py --config train/sv_config.yaml \
  --run-name thr1gpu_ckpt --out-dir train/runs \
  --epochs 1 --max-steps 12 --limit-train-utts 400 --limit-val-utts 8 \
  --save-every-steps 3 2>&1 | tee "train/logs/thr1_${STAMP}.log"
T1_RC=${PIPESTATUS[0]}
echo "=== thr1 rc=$T1_RC ==="
echo "=== checkpoint files left on disk ==="
ls -la train/runs/thr1gpu_ckpt/ 2>&1 | head -12

echo "FOLLOWUP_RESULT a=$A_RC ddp=$DDP_RC thr4=$T4_RC thr1=$T1_RC stamp=$STAMP"
exit $(( A_RC || DDP_RC || T4_RC || T1_RC ))
