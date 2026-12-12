"""Pick failure samples that localise problems, and aggregate errors by block.

Usage:
  python failures.py --results out/stream660_test-clean.jsonl \
      --timestamps .../test-clean.json --out out/stream660_failures.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT_DEFAULT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--results", required=True)
    ap.add_argument("--timestamps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--block-ms", type=int, default=660,
                    help="used to place errors relative to block boundaries")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.root, "eval"))
    from lib import textnorm, wer

    ts = json.load(open(args.timestamps, encoding="utf-8"))
    ts_by_id = {u["utterance_id"]: u for u in ts["utterances"]}
    rows = [json.loads(line) for line in open(args.results, encoding="utf-8")]

    per = []
    for r in rows:
        ref = " ".join(textnorm.normalize(r["ref"])).split()
        hyp = r["hyp"].split()
        st = wer.wer_stats(ref, hyp)
        r["_st"] = st
        r["_ref"] = ref
        r["_hyp"] = hyp
        per.append(r)

    # error rate by position: deciles of the utterance, and distance to the
    # nearest block boundary (words ending just after a boundary are the ones a
    # block-causal model is most likely to lose)
    decile_err = [0] * 10
    decile_tot = [0] * 10
    near_boundary_err = [0, 0]   # [within 100 ms after a boundary, elsewhere]
    near_boundary_tot = [0, 0]
    boundary_ms = args.block_ms
    for r in per:
        rec = ts_by_id.get(r["key"])
        total_ms = (r.get("n_samples") or 0) / 16.0
        if rec is None or total_ms <= 0:
            continue
        ends = [w["end_ms"] for w in rec["words"]]
        err_idx = set()
        for op, ri, hi in r["_st"]["ops"]:
            if op != "match" and ri >= 0:
                err_idx.add(ri)
        for ri, end_ms in enumerate(ends):
            frac = min(0.999, end_ms / total_ms)
            d = int(frac * 10)
            decile_tot[d] += 1
            if ri in err_idx:
                decile_err[d] += 1
            since = end_ms % boundary_ms
            slot = 0 if since < 100 else 1
            near_boundary_tot[slot] += 1
            if ri in err_idx:
                near_boundary_err[slot] += 1

    worst = sorted(per, key=lambda x: -x["_st"]["wer"])[: args.top]
    ins = sorted(per, key=lambda x: -x["_st"]["ins"])[:3]
    rep = [r for r in per if any(a == b for a, b in zip(r["_ref"], r["_ref"][1:]))][:3]

    lines = [f"# Failure samples: {os.path.basename(args.results)}", ""]
    lines.append(f"- utterances: {len(per)}, corpus WER: "
                 f"{sum(r['_st']['errors'] for r in per)}/{sum(r['_st']['ref_len'] for r in per)}")
    lines.append("")

    def dump(title, items):
        lines.append(f"## {title}")
        for r in items:
            lines.append(f"### {r['key']}  WER={r['_st']['wer']:.3f} "
                         f"(S{r['_st']['sub']}/I{r['_st']['ins']}/D{r['_st']['del']})")
            lines.append(f"- ref: `{' '.join(r['_ref'])}`")
            lines.append(f"- hyp: `{' '.join(r['_hyp'])}`")
            diffs = []
            for op, ri, hi in r["_st"]["ops"]:
                if op == "match":
                    continue
                if op == "sub":
                    diffs.append(f"{r['_ref'][ri]}→{r['_hyp'][hi]}")
                elif op == "del":
                    diffs.append(f"-{r['_ref'][ri]}")
                else:
                    diffs.append(f"+{r['_hyp'][hi]}")
            lines.append(f"- edits: {' '.join(diffs)}")
            lines.append("")

    dump("worst utterances", worst)
    dump("most insertions (loop / hallucination)", ins)
    dump("reference contains an adjacent repeated word", rep)

    lines.append("## error rate by position in the utterance (deciles)")
    lines.append("| decile | errors | words | err % |")
    lines.append("|---|---|---|---|")
    for d in range(10):
        pct = 100.0 * decile_err[d] / decile_tot[d] if decile_tot[d] else 0.0
        lines.append(f"| {d} | {decile_err[d]} | {decile_tot[d]} | {pct:.1f} |")
    lines.append("")
    lines.append(f"## error rate by distance to the nearest block boundary ({boundary_ms} ms)")
    lines.append("| words ending | errors | words | err % |")
    lines.append("|---|---|---|---|")
    for slot, name in ((0, "within 100 ms after a boundary"), (1, "elsewhere")):
        pct = 100.0 * near_boundary_err[slot] / near_boundary_tot[slot] \
            if near_boundary_tot[slot] else 0.0
        lines.append(f"| {name} | {near_boundary_err[slot]} | "
                     f"{near_boundary_tot[slot]} | {pct:.1f} |")

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    print("[done]", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
