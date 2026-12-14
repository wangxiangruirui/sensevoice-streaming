#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
src=$(pwd -P)
repo=$(cd ../.. && pwd -P)
v3="$repo/v3"
out="$repo/runs/distillation"
student="$repo/runs/incumbent"
if (( $# > 1 )) || [[ ${1:-train} != train && ${1:-train} != resume ]]; then
    echo "Usage: bash run.sh [train|resume]" >&2
    exit 2
fi
for item in best_streaming_ctc.pt dev_e40.json recipe.json; do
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
scripts=(arm.py teacher.py train_tab.py reference_kd.py delay.py risk.cpp score.py report.py follow.py policy.py focus.py pairing.py)
if [[ -e run.started ]]; then
    echo "Existing run in $out. Start a new experiment in a clean worktree." >&2
    exit 1
fi
unset SV_TAB_RESUME_EPOCH
if [[ ${1:-train} == resume ]]; then
    sha256sum --quiet -c control/resume.sha256
    SV_TAB_RESUME_EPOCH=$(python -B -c 'import json; print(json.load(open("control/resume.json"))["epoch"])')
    export SV_TAB_RESUME_EPOCH
elif [[ -e control/resume.json || -e latest.pt || -e rank0.jsonl ]]; then
    echo "Existing training data detected. Use a new output directory or request resume." >&2
    exit 1
fi
python -B -m unittest discover -s "$src"
command -v torchrun >/dev/null
for file in "${scripts[@]}"; do cp "$src/$file" "$file"; done
python -B - "$student/best_streaming_ctc.pt" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

checkpoint = Path(sys.argv[1])
with checkpoint.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
expected = os.environ.get("BASELINE_SHA256")
if expected and digest != expected:
    raise SystemExit("BASELINE_SHA256 mismatch")
recipe = json.loads((checkpoint.parent/'recipe.json').read_text())
dev = json.loads((checkpoint.parent/'dev_e40.json').read_text())
if recipe['sha256'] != digest or dev['sha256'] != digest or dev['epoch'] != 40:
    raise SystemExit('baseline receipt mismatch')
source = dict(epoch=40, checkpoint=str(checkpoint), sha256=digest)
if os.environ.get("SV_TAB_RESUME_EPOCH"):
    receipt = json.loads(Path("control/resume.json").read_text())
    if receipt["baseline"] != digest or receipt["epoch"] <= 40:
        raise SystemExit("incompatible resume baseline")
Path("control/source.json").write_text(json.dumps(source, indent=2) + "\n")
PY
sha256sum "${scripts[@]}" control/source.json >control/manifest.sha256
if [[ -n "${SV_RISK_LIBRARY:-}" ]]; then
    # Optional prebuilt copy for compute images without a C++ toolchain.
    echo "${SV_RISK_SHA256:?Missing SV_RISK_SHA256}  $SV_RISK_LIBRARY" | sha256sum -c -
    cp "$SV_RISK_LIBRARY" risk.so
else
    g++ -O3 -std=c++11 -fPIC -shared risk.cpp -o risk.so
fi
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
if [[ -n ${SV_TAB_RESUME_EPOCH:-} ]]; then
    test -s "restored_e${SV_TAB_RESUME_EPOCH}.json"
    test -s "resume_smoke_e${SV_TAB_RESUME_EPOCH}.json"
fi
test -s training_done.json
"${launch[@]}" score.py
python -B report.py
test -s REPORT.md
python -B follow.py
test -s final.json
test -s baseline_archive/best_streaming_ctc.pt
test -s baseline_archive/recipe.json
date -Is >control/VERIFIED_DONE
echo 0 >job.status.tmp
mv job.status.tmp job.status
trap - EXIT
