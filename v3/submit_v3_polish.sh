#!/bin/bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
project_dir=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v3
cd "$project_dir"
out=results/v3_e32_polish
mkdir -p "$out"
exec 9>"$out/submit.lock"
flock -x 9
capacity=$(vc info)
active=$(vc list)
if awk -F '|' '$9 ~ /sv3-p8-clean/ {found=1} END {exit !found}' <<< "$active"; then
    echo "已有精修作业"
    exit 1
fi
chosen=
highest=-100000
for part in pdgpu-3090 pdgpu-a10; do
    available=$(awk -F '[ |/]+' -v p="$part" '$1==p {print $3-$2}' <<< "$capacity")
    [[ "$available" =~ ^[0-9]+$ ]]
    queue=$(vc list -p "$part")
    waiting=$(awk -F '|' '$3 ~ /Pending|Waiting/ {n++} END {print n+0}' <<< "$queue")
    score=$(( (available >= 8) * 10000 + (waiting == 0) * 1000 + available - waiting ))
    if (( score > highest )); then
        chosen=$part
        highest=$score
    fi
done
chosen=${1:-$chosen}
case "$chosen" in
    pdgpu-3090) extra=();;
    pdgpu-a10) extra=(--exclude d6-hpc-gpu-038);;
    *) exit 2;;
esac
vc submit -p "$chosen" -j sv3-p8-clean -n 1 -g 8 -c 48 -m 192G "${extra[@]}" \
    -i docker.v2.aispeech.com/sjtu/sjtu_yukai-xiangrui.wang-sensevoice:torch2.11.0-cu128 \
    --cmd "bash $project_dir/run_v3_polish.sh" -pj none
