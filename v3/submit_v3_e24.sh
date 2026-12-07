#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
project_dir=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v3
cd "$project_dir"
active=$(vc list)
if awk -F '|' '$9 ~ /sv31-e16-all|sv3-e24-r012/ && $4 ~ /Running|Pending|Waiting/ {found=1} END{exit !found}' <<< "$active"; then
    echo "前序作业或本作业仍在队列中。"
    exit 1
fi
vc submit -p pdgpu-a10 -j sv3-e24-r012 -n 1 -c 64 -m 192G -g 8 --exclude d6-hpc-gpu-038 -i docker.v2.aispeech.com/sjtu/sjtu_yukai-xiangrui.wang-sensevoice:torch2.11.0-cu128 --cmd "bash $project_dir/run_v3_e24.sh" -pj none
