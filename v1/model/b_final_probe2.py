import json
import os
import glob

ROOT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"
f = os.path.join(ROOT, "eval", "out", "final660_test-clean.jsonl")
rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
print("n rows", len(rows), "keys", list(rows[0].keys()))
print("row0", json.dumps(rows[0], ensure_ascii=False)[:500])
# pick shortest / median / longest by ref word count, with audio path resolvable
LS = "/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/LibriSpeech/test-clean"
def audio_of(key):
    p = os.path.join(LS, key.split("-")[0], key.split("-")[1], key + ".flac")
    return p if os.path.exists(p) else None
cand = [(len(r.get("ref", "").split()), r["key"]) for r in rows if r.get("key") and audio_of(r["key"])]
cand.sort()
print("n resolvable", len(cand))
for label, idx in [("short", 0), ("median", len(cand)//2), ("long", len(cand)-1)]:
    n, key = cand[idx]
    print(label, key, n, audio_of(key))
    row = next(r for r in rows if r["key"] == key)
    print("  ref:", row.get("ref"))
    print("  hyp:", row.get("hyp"))
    print("  hyp_raw:", row.get("hyp_raw"))
# latency summary if available
lat = os.path.join(ROOT, "eval", "out", "finaltiming660.latency.json")
if os.path.exists(lat):
    print("D latency:", json.dumps(json.load(open(lat)), ensure_ascii=False)[:800])
