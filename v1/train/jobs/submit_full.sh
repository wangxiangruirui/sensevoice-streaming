#!/bin/bash
# Submit the two-part full run. BOTH parts carry --exclude d6-hpc-gpu-038
# (that node's multi-GPU NCCL is broken since 2026-11-25 02:26).
# Part 1: epochs 1-6, Part 2: resume and finish epochs 7-12.
# LR schedule stays that of 12 epochs because both parts pass --epochs 12 and
# part 1 stops with --stop-after-epoch 6.
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT" || exit 1
IMG=docker.v2.aispeech.com/sjtu/sjtu_yukai-xiangrui.wang-sensevoice:torch2.11.0-cu128
EXCLUDE="--exclude d6-hpc-gpu-038"
BASE="bash $ROOT/train/jobs"

echo "=== submitting FULL_PLAN part 1 (epochs 1-6) ==="
vc submit -p pdgpu-a10 -j c-full-p1 -n 1 -c 32 -m 128G -g 4 $EXCLUDE -i "$IMG" \
  --cmd "$BASE/run_full_part1.sh" -pj none 2>&1 | tail -2

# Part 2 is submitted after part 1 completes (same command shape):
#   vc submit -p pdgpu-a10 -j c-full-p2 -n 1 -c 32 -m 128G -g 4 $EXCLUDE -i "$IMG" \
#     --cmd "$BASE/run_full_part2.sh" -pj none
echo "FULL_PLAN part1 submitted; part2 command documented above"
