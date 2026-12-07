#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export V3_RESULTS="$PWD/results/v3_e24_r012"
gate_results="$PWD/results/v3_gate1g"
mkdir -p "$V3_RESULTS" "$gate_results"
exec >> "$V3_RESULTS/job.log" 2>&1
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5 >> "$V3_RESULTS/gpu.csv" &
sampler=$!
finish() {
    local rc=$?
    trap - EXIT
    kill "$sampler" 2>/dev/null || true
    echo "$rc" > "$V3_RESULTS/job.status"
    if ! compgen -G "$V3_RESULTS/trip_*.json" >/dev/null && [[ ! -e "$V3_RESULTS/release_node" ]]; then
        echo "HOLD_START rc=$rc $(date -Is)" > "$V3_RESULTS/hold.status"
        timeout -k 1 1618 bash -c 'while [[ ! -e "$V3_RESULTS/release_node" ]]; do sleep 2; done' || true
        echo "HOLD_END $(date -Is)" >> "$V3_RESULTS/hold.status"
    fi
    exit "$rc"
}
trap finish EXIT
stage() {
    local name=$1 rc attempt
    shift
    [[ -e "$V3_RESULTS/$name.ok" ]] && return 0
    for attempt in 1 2 3; do
        if compgen -G "$V3_RESULTS/trip_*.json" >/dev/null; then return 1; fi
        echo "$(date -Is) $name attempt $attempt"
        if "$@" >> "$V3_RESULTS/$name.log" 2>&1; then
            touch "$V3_RESULTS/$name.ok"
            return 0
        else
            rc=$?
        fi
    done
    return "$rc"
}
first=${CUDA_VISIBLE_DEVICES:-0}
stage gate1g env CUDA_VISIBLE_DEVICES="${first%%,*}" V3_RESULTS="$gate_results" python -B gate.py
test -s "$gate_results/summary.json"
launch=(torchrun --standalone --nnodes=1 --nproc-per-node=8)
for epoch in 8 16 21 24; do
    export V3_END="$epoch" V3_DEV_MODEL="e$epoch"
    stage "train_e$epoch" "${launch[@]}" train.py
    stage "dev_e$epoch" "${launch[@]}" dev.py
done
stage averages python -B select_models.py average
for label in avg_cooldown avg_top3; do
    export V3_DEV_MODEL="$label"
    stage "dev_$label" "${launch[@]}" dev.py
done
stage export python -B select_models.py export
stage test_audio "${launch[@]}" test_eval.py audio
stage test_wall "${launch[@]}" test_eval.py wall
test -s "$V3_RESULTS/FINAL_V3_REPORT.md"
test -s "$V3_RESULTS/final_summary.json"
