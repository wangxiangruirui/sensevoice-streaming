#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True V3_POLISH=1
export V3_RESULTS="$PWD/results/v3_e32_polish"
gate="$V3_RESULTS/gate1g"
mkdir -p "$gate"
exec >> "$V3_RESULTS/job.log" 2>&1
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5 >> "$V3_RESULTS/gpu.csv" &
sampler=$!
finish() {
    local rc=$?
    kill "$sampler" 2>/dev/null || true
    echo "$rc" > "$V3_RESULTS/job.status"
}
trap finish EXIT
stage() {
    local name=$1 attempt rc
    shift
    for attempt in 1 2 3; do
        if compgen -G "$V3_RESULTS/trip_*.json" >/dev/null; then return 1; fi
        [[ -e "$V3_RESULTS/$name.ok" ]] && return 0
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
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i "${first%%,*}")
if [[ -f "$gate/summary.json" ]] && ! python -B -c 'import json,sys; assert json.load(open(sys.argv[1]))["gpu"] == sys.argv[2]' "$gate/summary.json" "$gpu"; then
    rm -f "$V3_RESULTS/gate1g.ok"
fi
stage gate1g env CUDA_VISIBLE_DEVICES="${first%%,*}" V3_RESULTS="$gate" python -B gate.py
launch=(torchrun --standalone --nnodes=1 --nproc-per-node=8)
stage train "${launch[@]}" polish_train.py
stage averages python -B polish_select.py average
for label in avg_tail3 avg_top3 avg_with_e24; do
    stage "dev_$label" env V3_DEV_MODEL="$label" "${launch[@]}" dev.py
done
stage export python -B polish_select.py export
stage test_audio "${launch[@]}" test_eval.py audio
stage v2_audio "${launch[@]}" test_eval.py v2_audio
stage test_wall "${launch[@]}" test_eval.py wall
test -s "$V3_RESULTS/FINAL_V3_POLISH_REPORT.md"
test -s "$V3_RESULTS/final_summary.json"
if ! compgen -G "$V3_RESULTS/trip_*.json" >/dev/null; then
    python -B polish_hold.py
fi
