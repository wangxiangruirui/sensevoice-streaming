#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
arm=$(pwd -P)
v3=$(cd .. && pwd -P)
repo=$(cd "$v3/.." && pwd -P)
root="$repo/runs/streaming"
baseline="$repo/runs/v2/dynamic_selected/best.pt"
prior="$repo/runs/baselines/old_e32/best_streaming_ctc.pt"
for split in train dev test; do
    test -s "$repo/data/manifest_$split.jsonl" || { echo "Missing data/manifest_$split.jsonl" >&2; exit 1; }
done
mkdir -p "$root/stage1/gate1g" "$root/gate1g"
exec 8>"$root/run.lock"
flock -n 8
cp training_recipe.json "$root/"
exec > >(tee -a "$root/job.log") 2>&1
export PYTHONPATH="$arm:$v3:$repo/data:$repo/v2/train:$repo/v2/model:$repo/v2/eval${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export V3_RESULTS="$root/stage1" V3_POLISH=0
first=${CUDA_VISIBLE_DEVICES:-0}
launch=(torchrun --standalone --nnodes=1 --nproc-per-node=8 entry.py)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 5 >> "$root/gpu.csv" &
sampler=$!
stage_name=setup
finish() {
    rc=$?
    kill "$sampler" 2>/dev/null || true
    echo "$rc" > "$root/job.status"
    echo "$(date -Is) $stage_name rc=$rc" | tee -a "$root/STATUS.md"
}
trap finish EXIT
stage() {
    local label=$1
    shift
    stage_name="$V3_RESULTS/$label"
    if compgen -G "$V3_RESULTS/trip_*.json" >/dev/null; then exit 1; fi
    if [[ -f "$stage_name.ok" ]]; then return 0; fi
    echo "$(date -Is) $stage_name"
    "$@" >>"$stage_name.log" 2>&1 || { rc=$?; tail -n 35 "$stage_name.log"; exit "$rc"; }
    touch "$stage_name.ok"
}
gate() {
    stage gate1g env CUDA_VISIBLE_DEVICES="${first%%,*}" V3_RESULTS="$V3_RESULTS/gate1g" python -B entry.py gate
}
gate
for epoch in 8 16 21 24; do
    export V3_END="$epoch" V3_DEV_MODEL="e$epoch"
    stage "train_e$epoch" "${launch[@]}" train
    stage "dev_e$epoch" "${launch[@]}" dev
done
stage averages python -B entry.py select_models average
for label in avg_cooldown avg_top3; do
    stage "dev_$label" env V3_DEV_MODEL="$label" "${launch[@]}" dev
done
stage export python -B entry.py select_models export
stage recipe python -B export_recipe.py
stage test_audio "${launch[@]}" benchmark audio
if [[ -s "$baseline" ]]; then
    stage test_wall "${launch[@]}" benchmark wall
fi
export V3_RESULTS="$root" V3_POLISH=1
gate
stage train "${launch[@]}" polish_train
stage averages python -B entry.py polish_select average
for label in avg_tail3 avg_top3 avg_with_e24; do
    stage "dev_$label" env V3_DEV_MODEL="$label" "${launch[@]}" dev
done
stage export python -B entry.py polish_select export
stage recipe python -B export_recipe.py
stage test_audio "${launch[@]}" benchmark audio
test -s "$root/test_wer_and_audio_latency.json"
if [[ -s "$baseline" && -s "$prior" ]]; then
    for mode in v2 old_e32 wall; do
        stage "test_$mode" "${launch[@]}" benchmark "$mode"
    done
    test -s "$root/FINAL_V3.1_REPORT.md"
    test -s "$root/final_summary.json"
else
    echo "Historical checkpoints unavailable. Skipped paired historical comparisons."
fi
