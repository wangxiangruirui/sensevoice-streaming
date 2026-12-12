"""Latency / word-commit analysis for streaming results.

Definitions (fixed before looking at numbers, see shared note):
  * a *whole word* is submitted when the block that contains the frame of its
    last emitted CTC token has been fully received and processed;
  * commit time is measured on the audio clock: the end of that block;
  * `wait_audio` = commit time - reference word end (ms)
  * `compute` = measured per-block encoder time, and cumulative time up to the
    block (reported separately, never added silently to the audio clock);
  * coverage = correctly matched reference words that have a hypothesis token
    span / all reference words.

Usage:
  python analyze_stream.py --results out/stream660_test-clean.jsonl \
      --timestamps .../test-clean.json --out out/stream660_test-clean.latency.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT_DEFAULT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--results", required=True)
    ap.add_argument("--timestamps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words-csv", default=None)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.root, "eval"))
    from lib import textnorm, wer
    from lib.tokmap import words_with_token_spans

    with open(args.timestamps, "r", encoding="utf-8") as fh:
        ts = json.load(fh)
    ts_by_id = {u["utterance_id"]: u for u in ts["utterances"]}

    results = [json.loads(line) for line in open(args.results, encoding="utf-8")]
    wait_ms, block_enc, all_enc = [], [], []
    n_ref = n_match = n_match_with_span = 0
    missing_key = 0
    word_rows = []
    utt_rows = []

    for it in results:
        rec = ts_by_id.get(it["key"])
        if rec is None:
            missing_key += 1
            continue
        ref_json_words = rec["words"]
        # flat normalised reference word list + owner (index into the JSON words,
        # which carry the reference end times).  Hyphenated entries in
        # LibriSpeech expand to two alignment tokens that share the owner.
        ref_norm, ref_owner = [], []
        for wi, w in enumerate(ref_json_words):
            parts = textnorm.normalize(w["word"])
            for p in parts:
                ref_norm.append(p)
                ref_owner.append(wi)
        tok_pieces = it.get("tok_pieces") or []
        hyp_words = words_with_token_spans(tok_pieces)
        hyp_norm, hyp_map = [], []
        for wi, (w, ids) in enumerate(hyp_words):
            norm = textnorm.normalize(w)
            if norm:
                hyp_norm.append(norm[0])
                hyp_map.append((wi, ids))
        n_ref += len(ref_norm)
        st = wer.wer_stats(ref_norm, hyp_norm)
        n_match += st["n_match"]

        blocks = it["blocks"]
        frames_per_block = [b["valid_len"] for b in blocks]
        cum_enc = 0.0
        cum_enc_ms = []
        for b in blocks:
            cum_enc += b["t_enc_s"]
            cum_enc_ms.append(cum_enc * 1000.0)
            block_enc.append(b["t_enc_s"] * 1000.0)
            all_enc.append(b["t_enc_s"] * 1000.0)
        cum_frames = []
        acc = 0
        for v in frames_per_block:
            acc += v
            cum_frames.append(acc)

        def block_of_frame(fr):
            for bi, cf in enumerate(cum_frames):
                if fr < cf:
                    return bi
            return len(cum_frames) - 1

        spans = it.get("tok_spans") or []
        # token index -> last frame
        last_frame = [s[2] for s in spans]
        for op, ri, hi in st["ops"]:
            if op != "match":
                continue
            wi, ids = hyp_map[hi]
            if not ids or not last_frame:
                continue
            tidx = ids[-1]
            if tidx >= len(last_frame):
                continue
            n_match_with_span += 1
            fr = last_frame[tidx]
            bi = block_of_frame(fr)
            b = blocks[bi]
            commit_audio_ms = b["end_sample"] / 16.0
            ref_end_ms = ref_json_words[ref_owner[ri]]["end_ms"]
            wait = commit_audio_ms - ref_end_ms
            wait_ms.append(wait)
            row = {
                "key": it["key"],
                "ref_word": ref_json_words[ref_owner[ri]]["word"],
                "ref_end_ms": ref_end_ms,
                "block_index": bi,
                "frame": fr,
                "commit_audio_ms": round(commit_audio_ms, 2),
                "wait_ms": round(wait, 2),
                "cum_compute_ms": round(cum_enc_ms[bi], 2),
                "block_enc_ms": round(b["t_enc_s"] * 1000.0, 3),
                "correct": True,
            }
            word_rows.append(row)
        utt_rows.append({"key": it["key"], "wer": st["wer"], "n_ref": len(ref_norm),
                         "n_match": st["n_match"]})
    audio_s = 0.0
    for it in results:
        n = it.get("n_samples")
        if n:
            audio_s += n / 16000.0

    summary = {
        "results": args.results,
        "subset_results": len(results),
        "n_ref_words": n_ref,
        "n_matched_words": n_match,
        "n_matched_with_span": n_match_with_span,
        "coverage_matched_over_ref": (n_match / n_ref) if n_ref else None,
        "coverage_span_over_ref": (n_match_with_span / n_ref) if n_ref else None,
        "missing_timestamp_records": missing_key,
        "wait_audio_ms": {
            "n": len(wait_ms),
            "mean": (sum(wait_ms) / len(wait_ms)) if wait_ms else None,
            "median": pct(wait_ms, 50),
            "p90": pct(wait_ms, 90),
            "p99": pct(wait_ms, 99),
            "min": min(wait_ms) if wait_ms else None,
            "max": max(wait_ms) if wait_ms else None,
            "frac_negative": (sum(1 for x in wait_ms if x < 0) / len(wait_ms)) if wait_ms else None,
        },
        "block_enc_ms": {
            "n_blocks": len(block_enc),
            "median": pct(block_enc, 50),
            "p90": pct(block_enc, 90),
            "mean": (sum(block_enc) / len(block_enc)) if block_enc else None,
        },
        "audio_s": audio_s,
        "rtf_enc_median_based": (pct(block_enc, 50) * len(block_enc) / 1000.0 / audio_s)
        if block_enc and audio_s else None,
        "rtf_enc_sum_based": (sum(block_enc) / 1000.0 / audio_s) if audio_s else None,
        "note": ("wait_audio is on the audio clock only; model compute is reported "
                 "separately (block_enc_ms / cum_compute_ms in the word CSV)"),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.words_csv:
        with open(args.words_csv, "w", encoding="utf-8") as fh:
            cols = ["key", "ref_word", "ref_end_ms", "block_index", "frame",
                    "commit_audio_ms", "wait_ms", "cum_compute_ms", "block_enc_ms"]
            fh.write(",".join(cols) + "\n")
            for r in word_rows:
                fh.write(",".join(str(r[c]) for c in cols) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
