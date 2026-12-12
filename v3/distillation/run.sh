#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=$(pwd -P)
repo=$(cd ../.. && pwd -P)
v3="$repo/v3"
out="$repo/runs/distillation"
student="$repo/runs/streaming"
mode=${1:-train}
case "$mode" in
    train|follow) ;;
    *) echo "Usage: bash run.sh [train|follow]" >&2; exit 2 ;;
esac
for item in e32.pt e32_full.json training_recipe.json; do
    test -s "$student/$item" || { echo "Missing $student/$item" >&2; exit 1; }
done
for split in train dev test; do
    test -s "$repo/data/manifest_$split.jsonl" || { echo "Missing data/manifest_$split.jsonl" >&2; exit 1; }
done
mkdir -p "$out/control" "$out/runtime/elastic"
cd "$out"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export V3_POLISH=0 V3_RESULTS="$PWD" PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:$v3/streaming:$v3:$repo/data:$repo/v2/train:$repo/v2/model:$repo/v2/eval${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$PWD/runtime/cache" TORCH_HOME="$PWD/runtime/torch" HF_HOME="$PWD/runtime/hf"
export MODELSCOPE_CACHE="$PWD/runtime/modelscope" MPLCONFIGDIR="$PWD/runtime/matplotlib"
export CUDA_CACHE_PATH="$PWD/runtime/cuda" NUMBA_CACHE_DIR="$PWD/runtime/numba" TRITON_CACHE_DIR="$PWD/runtime/triton"
exec 8>run.lock
flock -n 8
# Use an isolated snapshot so relative writes, compiled code and logs stay in runs/.
scripts=(arm.py teacher.py train_tab.py reference_kd.py delay.py risk.cpp score.py report.py follow.py policy.py)
if [[ "$mode" == follow ]]; then
    test -s control/VERIFIED_DONE
    test ! -e overnight/decision_e36.json
    sha256sum -c control/manifest.sha256
    exec python -Bu follow.py
fi
if [[ -e run.started ]]; then
    echo "Existing run in $out. Use follow after completion or start in a clean worktree." >&2
    exit 1
fi
command -v g++ >/dev/null
command -v torchrun >/dev/null
for file in "${scripts[@]}"; do cp "$src/$file" "$file"; done
python -B - "$student/e32.pt" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

checkpoint = Path(sys.argv[1])
with checkpoint.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
expected = os.environ.get("E32_SHA256")
if expected and digest != expected:
    raise SystemExit("E32_SHA256 mismatch")
source = dict(epoch=32, checkpoint=str(checkpoint), sha256=digest)
Path("control/source.json").write_text(json.dumps(source, indent=2) + "\n")
PY
sha256sum "${scripts[@]}" control/source.json >control/manifest.sha256
g++ -O3 -std=c++11 -fPIC -shared risk.cpp -o risk.so
( set -o noclobber; date -Is >run.started )
exec >>job.log 2>&1
finish() {
    local rc=$?
    echo "$rc" >job.status.tmp
    mv job.status.tmp job.status
}
trap finish EXIT
hostname
date -Is
nvidia-smi --query-gpu=index,name,memory.total --format=csv
sha256sum -c control/manifest.sha256
launch=(torchrun --log-dir "$PWD/runtime/elastic" --standalone --nnodes=1 --nproc-per-node=8)
"${launch[@]}" train_tab.py
test -s smoke.json
"${launch[@]}" score.py
python -B report.py
test -s REPORT.md
test -s e32_archive/best_streaming_ctc.pt
test -s e32_archive/recipe.json
date -Is >control/VERIFIED_DONE
echo 0 >job.status.tmp
mv job.status.tmp job.status
trap - EXIT
