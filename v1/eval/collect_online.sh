#!/bin/bash
# Wait for all six online-eval jsonls to be complete, then run the analysis.
set -u
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream
cd "$ROOT/eval"
mkdir -p online_final

want_for() {
  case "$1" in
    *_test-clean.jsonl) echo 2620 ;;
    *_test-other.jsonl) echo 2939 ;;
    *) echo 0 ;;
  esac
}

echo "[collect] waiting for online jsonls" >> logs/online_analysis.log
while true; do
  pending=0
  status=""
  for f in online_final/online_300_test-clean.jsonl online_final/online_300_test-other.jsonl \
           online_final/online_660_test-clean.jsonl online_final/online_660_test-other.jsonl \
           online_final/online_960_test-clean.jsonl online_final/online_960_test-other.jsonl; do
    want=$(want_for "$f")
    if [ -f "$f" ]; then got=$(wc -l < "$f"); else got=0; fi
    status="$status $(basename "$f"):$got/$want"
    if [ "$got" -lt "$want" ]; then pending=$((pending+1)); fi
  done
  if [ "$pending" -eq 0 ]; then
    echo "[collect] all complete:$status" >> logs/online_analysis.log
    break
  fi
  sleep 30
done

python online_analyze.py --tiers 300,660,960 --subsets test-clean,test-other \
  --out online_final/summary.json >> logs/online_analysis.log 2>&1
echo "[collect] ALLDONE" >> logs/online_analysis.log
