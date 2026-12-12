"""Dump the exact dev-clean utterance list used by the pilot evaluation.

D re-evaluates ``train/runs/pilot1g_5k_lr1e4/best.pt`` independently, so she
needs the *same* 300 sentences.  The rule used by ``evaluate`` is

    items = load_items("dev-clean")                    # A's svstream manifest, file order
    rng   = random.Random(cfg["seed"])
    items = rng.sample(items, max_utts)                # max_utts = 300 (--limit-val-utts)
    dataset filters (min_frames / max_frames / CTC feasibility) are then applied

This script reproduces that rule from the pilot's own config snapshot, verifies
that no sampled utterance is dropped by the filters, and writes
``train/logs/pilot1g_dev_utts.json`` with seed, rule, and the ordered id list.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_stream_lib as L  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="pilot1g_5k_lr1e4")
    ap.add_argument("--subset", default="dev-clean")
    ap.add_argument("--max-utts", type=int, default=300)
    ap.add_argument("--tier", type=int, default=11)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = L.ROOT
    snap = os.path.join(root, "train", "runs", args.run_name, "config.snapshot.json")
    with open(snap, encoding="utf-8") as fh:
        cfg = json.load(fh)
    seed = int(cfg["seed"])
    md = cfg["model_dir"]

    items = L.load_items(args.subset, cfg["data"]["json_dir"],
                         cfg["data"].get("source", "auto"))
    ids_all = [it["utt_id"] for it in items]
    rng = random.Random(seed)
    sampled = rng.sample(items, args.max_utts)
    ids_sampled = [it["utt_id"] for it in sampled]

    tok = L.SpTokenizer(os.path.join(md, "chn_jpn_yue_eng_ko_spectok.bpe.model"),
                        os.path.join(md, "tokens.json"))
    fe = L.StreamingFrontend(os.path.join(md, "am.mvn"),
                             dither=cfg["data"]["dither"])
    ds = L.LibriSpeechStreamDataset(
        sampled, tok, fe, [args.tier], seed=seed,
        min_frames=cfg["data"]["min_frames"],
        max_frames=cfg["data"]["max_frames"], fixed_tier=args.tier,
        dither=cfg["data"]["dither"],
        target_case=cfg["data"].get("target_case", "lower"))
    ids_kept = [it["utt_id"] for it in ds.items]

    out = dict(
        source="A svstream manifest" if cfg["data"].get("source", "auto") != "json"
               else "timestamp-v1 JSON",
        subset=args.subset,
        seed=seed,
        rule=("items = load_items(subset); rng = random.Random(seed); "
              f"items = rng.sample(items, {args.max_utts}); dataset filters applied"),
        config_snapshot=os.path.relpath(snap, root),
        total_subset_utterances=len(ids_all),
        n_sampled=len(ids_sampled),
        n_evaluated=len(ids_kept),
        dropped_by_filters=[x for x in ids_sampled if x not in set(ids_kept)],
        match_expected=bool(ids_sampled == ids_kept),
        utterance_ids=ids_kept,
    )
    dst = args.out or os.path.join(root, "train", "logs", "pilot1g_dev_utts.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "utterance_ids"},
                     indent=2, ensure_ascii=False))
    print("first10", out["utterance_ids"][:10])
    print("DEV_UTTS_RESULT", "OK" if out["match_expected"] else "MISMATCH", dst)
    return 0 if out["match_expected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
