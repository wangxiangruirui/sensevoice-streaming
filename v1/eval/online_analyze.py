"""Analyse the full incremental online run: WER, online-vs-reference diff, latency.

Inputs:
  eval/online_final/online_{tier}_{subset}.jsonl   (from online_eval.py)
  eval/out/final{tier}_{subset}.jsonl              (whole-sentence masked reference)
  librispeech-word-timestamps-v1/json/{subset}.json  (reference word end times)

Outputs:
  eval/online_final/summary.json   (+ printed report)

Latency model (audio clock, includes compute):
  block b audio arrives at        audio_end_b = end_sample/16 ms
  compute may start at            start_b   = max(audio_end_b, finish_{b-1})
  compute finishes at             finish_b  = start_b + feat_b + fwd_b
  backlog_b                       = max(0, finish_{b-1} - audio_end_b)
  word confirmation latency       = finish_b(last token) - ref_word_end
                                  = (audio_end_b - ref_end) + queue_b + compute_b
  A word counts as submitted when the block holding its last CTC token has been
  received *and* computed; only correctly matched words are scored.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"
JSON_DIR = "/hpc_stor03/sjtu_home/xiangrui.wang/librispeech-word-timestamps-v1/json"


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="300,660,960")
    ap.add_argument("--subsets", default="test-clean,test-other")
    ap.add_argument("--online-dir", default=os.path.join(ROOT, "eval", "online_final"))
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "online_final", "summary.json"))
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(ROOT, "eval"))
    from lib import textnorm, wer
    from lib.tokmap import words_with_token_spans

    out = {"blocks_latency_model": "see docstring", "cells": {}}
    ts_cache = {}

    def ts(subset):
        if subset not in ts_cache:
            d = json.load(open(os.path.join(JSON_DIR, f"{subset}.json"), encoding="utf-8"))
            ts_cache[subset] = {u["utterance_id"]: u for u in d["utterances"]}
        return ts_cache[subset]

    for tier in [int(x) for x in args.tiers.split(",")]:
        for subset in [s for s in args.subsets.split(",") if s]:
            on_path = os.path.join(args.online_dir, f"online_{tier}_{subset}.jsonl")
            ref_path = os.path.join(ROOT, "eval", "out", f"final{tier}_{subset}.jsonl")
            if not os.path.exists(on_path):
                print(f"[skip] {on_path} missing")
                continue
            online = [json.loads(l) for l in open(on_path, encoding="utf-8")]
            refs = {json.loads(l)["key"]: json.loads(l)["hyp"]
                    for l in open(ref_path, encoding="utf-8")}
            tsd = ts(subset)

            wait_ms, queue_ms, comp_ms, total_ms = [], [], [], []
            n_ref = n_match = n_span = 0
            fwd_all, feat_all, backlog_all = [], [], []
            audio_s = 0.0
            same_hyp = diff_hyp = 0
            same_errors_diff_hyp = 0
            on_errors = ref_errors = 0
            diff_examples = []

            for r in online:
                uid = r["utt_id"]
                ref_norm, owner = [], []
                rec = tsd.get(uid)
                for wi, w in enumerate(rec["words"] if rec else []):
                    for p in textnorm.normalize(w["word"]):
                        ref_norm.append(p)
                        owner.append(wi)
                hyp_words = words_with_token_spans(r["tok_pieces"])
                hyp_norm, hyp_map = [], []
                for wi, (w, ids) in enumerate(hyp_words):
                    norm = textnorm.normalize(w)
                    if norm:
                        hyp_norm.append(norm[0])
                        hyp_map.append((wi, ids))
                st = wer.wer_stats(ref_norm, hyp_norm)
                n_ref += len(ref_norm)
                n_match += st["n_match"]
                on_errors += st["errors"]
                # ---- reference-side per-utterance errors
                ref_hyp = refs.get(uid, "").split()
                st_ref = wer.wer_stats(ref_norm, ref_hyp)
                ref_errors += st_ref["errors"]
                if r["hyp"] == refs.get(uid, ""):
                    same_hyp += 1
                else:
                    diff_hyp += 1
                    if st["errors"] == st_ref["errors"]:
                        same_errors_diff_hyp += 1
                    if len(diff_examples) < 8:
                        diffs = []
                        for op, ri, hi in st["ops"]:
                            if op == "match":
                                continue
                            if op == "sub":
                                diffs.append(f"{ref_norm[ri]}->{hyp_norm[hi]}")
                            elif op == "del":
                                diffs.append(f"-{ref_norm[ri]}")
                            else:
                                diffs.append(f"+{hyp_norm[hi]}")
                        diff_examples.append({
                            "utt": uid,
                            "errors_online": st["errors"],
                            "errors_ref": st_ref["errors"],
                            "edits": diffs[:12],
                            "hyp_online": r["hyp"][:160],
                            "hyp_ref": refs.get(uid, "")[:160],
                        })
                # ---- latency
                if rec is not None and st["n_match"]:
                    blocks = r["blocks"]
                    for op, ri, hi in st["ops"]:
                        if op != "match":
                            continue
                        wi, ids = hyp_map[hi]
                        if not ids or ids[-1] >= len(r["tok_finish_ms"]):
                            continue
                        n_span += 1
                        t_fin = r["tok_finish_ms"][ids[-1]]
                        t_cmt = r["tok_commit_ms"][ids[-1]]
                        b = blocks[r["tok_block"][ids[-1]]]
                        ref_end = rec["words"][owner[ri]]["end_ms"]
                        wait_ms.append(t_cmt - ref_end)
                        queue_ms.append(b["backlog_ms"])
                        comp_ms.append(b["feat_ms"] + b["fwd_ms"])
                        total_ms.append(t_fin - ref_end)
                for b in r["blocks"]:
                    fwd_all.append(b["fwd_ms"])
                    feat_all.append(b["feat_ms"])
                    backlog_all.append(b["backlog_ms"])
                audio_s += r["n_samples"] / 16000.0

            n_utt = len(online)
            cell = {
                "tier_ms": tier, "subset": subset, "n_utt": n_utt,
                "online_wer": (on_errors / n_ref) if n_ref else None,
                "reference_wer": (ref_errors / n_ref) if n_ref else None,
                "online_errors": on_errors, "reference_errors": ref_errors,
                "ref_words": n_ref,
                "same_hyp_utts": same_hyp, "diff_hyp_utts": diff_hyp,
                "diff_hyp_but_same_error_count": same_errors_diff_hyp,
                "online_coverage_matched_over_ref": (n_match / n_ref) if n_ref else None,
                "n_scored_words": n_span,
                "word_confirm_ms": {
                    "n": len(total_ms),
                    "median": pct(total_ms, 50), "p90": pct(total_ms, 90),
                    "p99": pct(total_ms, 99), "mean": sum(total_ms) / len(total_ms)
                    if total_ms else None,
                },
                "wait_audio_ms": {"median": pct(wait_ms, 50), "p90": pct(wait_ms, 90),
                                  "p99": pct(wait_ms, 99)},
                "queue_ms": {"median": pct(queue_ms, 50), "p90": pct(queue_ms, 90),
                             "max": max(queue_ms) if queue_ms else None},
                "compute_ms": {"median": pct(comp_ms, 50), "p90": pct(comp_ms, 90),
                               "max": max(comp_ms) if comp_ms else None},
                "per_block_fwd_ms": {"median": pct(fwd_all, 50), "p90": pct(fwd_all, 90),
                                     "max": max(fwd_all) if fwd_all else None},
                "per_block_feat_ms": {"median": pct(feat_all, 50),
                                      "p90": pct(feat_all, 90)},
                "n_blocks": len(fwd_all),
                "max_backlog_ms": max(backlog_all) if backlog_all else None,
                "audio_s": round(audio_s, 1),
                "rtf": (sum(feat_all) + sum(fwd_all)) / 1000.0 / audio_s if audio_s else None,
                "diff_examples": diff_examples[:5],
            }
            out["cells"][f"{tier}_{subset}"] = cell
            print(f"[{tier} {subset}] online WER {cell['online_wer']*100:.3f}%  "
                  f"ref {cell['reference_wer']*100:.3f}%  same_hyp {same_hyp}/{n_utt}  "
                  f"confirm med {cell['word_confirm_ms']['median']} p90 "
                  f"{cell['word_confirm_ms']['p90']}  RTF {cell['rtf']:.3f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("[done]", args.out)


if __name__ == "__main__":
    main()
