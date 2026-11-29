#!/usr/bin/env python
"""Materialise the split manifests every agent should read instead of the raw JSON.

Writes into ``data/``:

    manifest_train.jsonl   train-clean-100 + train-clean-360 + train-other-500
    manifest_dev.jsonl     dev-clean + dev-other
    manifest_test.jsonl    test-clean + test-other
    splits.json            subset -> role, expected and actual counts
    counts.json            per-subset utterance / word counts

Each JSONL line is one utterance with the fields the brief requires:
utterance_id, audio (relative), audio_path (absolute), transcript, sample_rate,
num_samples, duration_ms, speaker_id, chapter_id, words (word + ms boundaries).

Usage:
    python build_manifest.py [--out-dir data] [--limit N]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from svstream import const
from svstream import manifest as M


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=const.DATA_DIR)
    ap.add_argument("--limit", type=int, default=None,
                    help="debug: stop after N utterances per split")
    ap.add_argument("--skip-counts", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    counts = {}
    if not args.skip_counts:
        t0 = time.time()
        for subset in (const.TRAIN_SUBSETS + const.DEV_SUBSETS
                       + const.TEST_SUBSETS):
            raw = M.load_split_raw(subset)
            n = len(raw["utterances"])
            n_words = sum(len(u.get("words", [])) for u in raw["utterances"])
            declared = (raw.get("counts") or {})
            counts[subset] = {
                "utterances": n,
                "words": n_words,
                "declared_utterances": declared.get("utterances"),
                "declared_words": declared.get("words"),
                "subset_name": raw.get("subset"),
                "schema_version": raw.get("schema_version"),
                "time_unit": raw.get("time_unit"),
                "time_origin": raw.get("time_origin"),
                "interval_convention": raw.get("interval_convention"),
                "audio_root": raw.get("audio_root"),
            }
            print("%-16s utterances=%7d words=%9d declared=%s match=%s"
                  % (subset, n, n_words, declared.get("utterances"),
                     declared.get("utterances") == n))
        train_total = sum(counts[s]["utterances"] for s in const.TRAIN_SUBSETS)
        print("TRAIN TOTAL = %d expected %d match=%s"
              % (train_total, const.EXPECTED_TRAIN_TOTAL,
                 train_total == const.EXPECTED_TRAIN_TOTAL))
        counts["_train_total"] = train_total
        counts["_train_total_expected"] = const.EXPECTED_TRAIN_TOTAL
        counts["_train_total_match"] = train_total == const.EXPECTED_TRAIN_TOTAL
        print("counts done in %.1fs" % (time.time() - t0))
        with io.open(os.path.join(args.out_dir, "counts.json"), "w",
                     encoding="utf-8") as fh:
            json.dump(counts, fh, ensure_ascii=False, indent=1)

    written = {}
    for split, subsets in const.SPLITS.items():
        path = os.path.join(args.out_dir, "manifest_%s.jsonl" % split)
        t0 = time.time()
        n = M.write_manifest_jsonl(subsets, path, limit=args.limit)
        size = os.path.getsize(path)
        written[split] = {"path": path, "utterances": n, "bytes": size,
                          "subsets": list(subsets)}
        print("%-6s %7d utterances -> %s (%.1f MB, %.1fs)"
              % (split, n, path, size / 1e6, time.time() - t0))

    splits = {
        "generated_by": "agent-a/build_manifest.py",
        "audio_root": const.AUDIO_ROOT,
        "timestamp_json_dir": const.TIMESTAMP_JSON_DIR,
        "roles": {k: list(v) for k, v in const.SPLITS.items()},
        "files": written,
        "expected_counts": const.EXPECTED_COUNTS,
        "expected_train_total": const.EXPECTED_TRAIN_TOTAL,
        "actual_train_total": (
            sum(counts[s]["utterances"] for s in const.TRAIN_SUBSETS)
            if counts and not args.skip_counts else None),
        "note": "train = 3 subsets (training), dev = 2 subsets (validation), "
                "test = 2 subsets (final evaluation only)",
    }
    with io.open(os.path.join(args.out_dir, "splits.json"), "w",
                 encoding="utf-8") as fh:
        json.dump(splits, fh, ensure_ascii=False, indent=1)
    print("wrote", os.path.join(args.out_dir, "splits.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
