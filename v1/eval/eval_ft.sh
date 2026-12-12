#!/bin/bash
# Evaluate a fine-tuned streaming checkpoint with D's harness.
#
#   bash eval/eval_ft.sh <ckpt.pt> dev      # 3 tiers x dev-clean/dev-other (400 utts each)
#   bash eval/eval_ft.sh <ckpt.pt> [TAG]    # full test-clean/test-other + latency + failures
#
# Results:
#   dev mode : eval/out/devcheck_<run>.json  (+ per-cell jsonl), log eval/logs/devcheck_<run>.log
#   test mode: eval/out/<TAG><tier>_test-*.summary.json, <TAG>timing660.latency.json, ...
set -euo pipefail

CKPT=${1:?usage: eval_ft.sh /path/to/ckpt.pt [dev|TAG]}
MODE=${2:-ft}
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
IMG=docker.v2.aispeech.com/sjtu/sjtu_yukai-xiangrui.wang-sensevoice:torch2.11.0-cu128
TS=/hpc_stor03/sjtu_home/xiangrui.wang/librispeech-word-timestamps-v1/json
cd "$ROOT/eval"

submit() {  # $1 = job name, $2 = command
  vc submit -p pdgpu-a10 -j "$1" -n 1 -c 8 -m 32G -g 1 -i "$IMG" --cmd "$2" -pj none
}

if [ ! -f "$CKPT" ]; then
  echo "checkpoint not found: $CKPT" >&2
  exit 1
fi
RUN=$(basename "$(dirname "$CKPT")")

if [ "$MODE" = "dev" ]; then
  submit "d-dev-$RUN" "cd $ROOT/eval && python check_pilot.py --ckpt $CKPT \
    --dev-subsets dev-clean,dev-other --block-ms-list 300,660,960 --dev-utts 400 \
    --test-utts 0 --out out/devcheck_${RUN}.json > logs/devcheck_${RUN}.log 2>&1"
  echo "submitted dev check for $CKPT (run=$RUN)"
  echo "result: $ROOT/eval/out/devcheck_${RUN}.json   log: $ROOT/eval/logs/devcheck_${RUN}.log"
  exit 0
fi

TAG=$MODE
for C in 300 660 960; do
  submit "d-${TAG}${C}" "cd $ROOT/eval && python run_stream_ref_wer.py --block-ms $C \
    --subsets test-clean,test-other --model-pt $CKPT \
    --out-prefix out/${TAG}${C} > logs/${TAG}${C}_wer.log 2>&1"
done

submit "d-${TAG}timing" "cd $ROOT/eval && python run_stream_baseline.py --subset test-clean \
  --block-ms 660 --limit 200 --model-pt $CKPT --out out/${TAG}timing660.jsonl \
  > logs/${TAG}timing660.log 2>&1 && python analyze_stream.py \
  --results out/${TAG}timing660.jsonl --timestamps $TS/test-clean.json \
  --out out/${TAG}timing660.latency.json --words-csv out/${TAG}timing660.words.csv \
  >> logs/${TAG}timing660.log 2>&1"

submit "d-${TAG}fail" "cd $ROOT/eval && python failures.py \
  --results out/${TAG}660_test-clean.jsonl --timestamps $TS/test-clean.json \
  --block-ms 660 --out out/failures_${TAG}660_test-clean.md > logs/${TAG}fail.log 2>&1"

echo "submitted 5 jobs; results land in $ROOT/eval/out/${TAG}* and logs/${TAG}*"
echo "note: d-${TAG}fail needs out/${TAG}660_test-clean.jsonl, i.e. run it after that job completes"
