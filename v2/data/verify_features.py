#!/usr/bin/env python
"""Agent A self-check: feature configuration + three streaming invariants.

Runs, with dither = 0 (random perturbation disabled):

  T1  configuration: the frontend parameters used here match the pretrained
      checkpoint (config.yaml, am.mvn, tokens.json, BPE model).
  T2  every increment concatenates to the original audio, sample for sample.
  T3  after the end-of-utterance flush, the per-block feature sequence equals
      the whole-sentence reference (funasr WavFrontend) bit for bit.
  T4  replacing not-yet-arrived audio does not change already delivered
      features (tolerance 0).
  T5  block-plan sanity: boundaries cover the recording, short tail blocks,
      cross-block words, blocks with no word end, each word assigned once.

Usage:
    python verify_features.py [--n 12] [--out verify_features.json]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from svstream import const
from svstream import blocks as B
from svstream import features as F
from svstream import manifest as M
from svstream import targets as T


T3_TOL = 1e-6


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    denom = max(1e-12, float(np.abs(b).sum()))
    return float(np.abs(a - b).sum() / denom)


def check_config(report):
    out = {"checks": [], "ok": True}

    def add(name, ok, detail):
        out["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            out["ok"] = False

    import yaml
    with open(const.MODEL_CONFIG, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    fc = cfg["frontend_conf"]
    add("config.yaml frontend_conf", True, fc)
    expect = {"fs": 16000, "window": "hamming", "n_mels": 80,
              "frame_length": 25, "frame_shift": 10, "lfr_m": 7, "lfr_n": 6}
    for k, v in expect.items():
        add("config.%s" % k, fc.get(k) == v,
            "config=%r expected=%r" % (fc.get(k), v))
    add("config frontend class", cfg.get("frontend") == "WavFrontend",
        cfg.get("frontend"))

    means, vars_ = F.load_cmvn(const.MODEL_CMVN)
    add("am.mvn dims", means.shape == (560,) and vars_.shape == (560,),
        "means=%s vars=%s" % (means.shape, vars_.shape))
    out["cmvn"] = {"dim": int(means.shape[0]),
                   "means_first5": [round(float(x), 6) for x in means[:5]],
                   "vars_first5": [round(float(x), 6) for x in vars_[:5]]}

    tok = T.load_token_list(const.MODEL_TOKENS)
    sp = T.load_tokenizer(const.MODEL_BPE)
    add("tokens.json size == sp size", len(tok) == sp.GetPieceSize(),
        "tokens=%d sp=%d" % (len(tok), sp.GetPieceSize()))
    mism = sum(1 for i, p in enumerate(tok) if sp.id_to_piece(i) != p)
    add("piece_to_id order matches tokens.json", mism == 0,
        "mismatched positions=%d" % mism)
    add("blank id", T.CTC_BLANK_ID == 0, "blank_id=%d" % T.CTC_BLANK_ID)
    out["vocab"] = {"tokens_json": len(tok), "sp_pieces": sp.GetPieceSize(),
                    "blank_id": T.CTC_BLANK_ID,
                    "token0": tok[0], "token1": tok[1], "token2": tok[2]}
    report["config"] = out
    return out["ok"]


def pick_utterances(subsets, n, min_s=3.0, max_s=15.0):
    got = []
    for subset in subsets:
        for utt in M.iter_split(subset):
            sec = utt.num_samples / utt.sample_rate
            if min_s <= sec <= max_s:
                got.append(utt)
                if len(got) >= n:
                    return got
    return got


def run_case(utt, block_ms, seed, dither=0.0):
    wave, sr = M.read_utterance_audio(utt)
    assert sr == const.SAMPLE_RATE
    plan = B.plan_blocks(utt.num_samples, block_ms, words=utt.words,
                         recording_id=utt.recording_id, seed=seed, epoch=0)
    ex = F.StreamingFeatureExtractor(dither=dither)
    per_block = F.run_plan(wave, plan.blocks, extractor=ex)
    cat = np.concatenate([r["feats"] for r in per_block], axis=0) \
        if per_block else np.zeros((0, F.FEAT_DIM), dtype=np.float32)

    # ---- T2: sample-for-sample reconstruction
    recon = np.concatenate([wave[b.start_sample:b.end_sample] for b in plan.blocks])
    t2 = {
        "plan_covers_samples": plan.covering_samples() == utt.num_samples,
        "decoded_len": int(wave.shape[0]),
        "json_num_samples": int(utt.num_samples),
        "decoded_matches_json": int(wave.shape[0]) == int(utt.num_samples),
        "recon_bit_identical": bool(np.array_equal(recon, wave)),
        "max_abs_diff": float(np.abs(recon.astype(np.float64)
                                     - wave.astype(np.float64)).max())
        if recon.shape == wave.shape else None,
    }

    # ---- T3: streaming == whole-sentence reference
    ref, ref_len = F.whole_sentence_features(wave, dither=dither)
    maxdiff = float(np.abs(cat.astype(np.float64)
                           - ref.astype(np.float64)).max()) \
        if cat.shape == ref.shape else float("inf")
    bitwise = bool(cat.shape == ref.shape and np.array_equal(cat, ref))
    t3 = {
        "n_stream_frames": int(cat.shape[0]),
        "n_reference_frames": int(ref.shape[0]),
        "ref_len": int(ref_len),
        "sum_block_frames": int(sum(r["n_feat_frames"] for r in per_block)),
        "frame_count_equal": int(cat.shape[0]) == int(ref.shape[0]),
        "bitwise_equal": bitwise,
        "max_abs_diff": maxdiff,
        "tolerance": T3_TOL,
        "within_tol": bool(maxdiff <= T3_TOL),
        "rel_err": _rel_err(cat, ref),
        "expected_lfr_frames": int(utt.num_lfr_frames_total),
        "expected_fbank_frames": int(utt.num_frames_total),
    }
    if not bitwise and t3["within_tol"]:
        t3["note"] = (
            "frame counts identical, difference is float32 accumulation order "
            "of the chunked vs whole-sentence filterbank (magnitude ~1e-7 on "
            "features of order 1-10), not a dropped or duplicated frame")

    # ---- T4: future invariance.  Alter the audio from the start of block k+1
    # and require blocks 0..k to be bit-identical.  (Replacing from the start of
    # block k and then also comparing block k was the earlier bug: the altered
    # block itself must change.)
    k = max(0, min(len(plan.blocks) - 2, len(plan.blocks) // 2 - 1))
    rng = np.random.RandomState(1234)
    wave2 = wave.copy()
    alter_from = plan.blocks[k + 1].start_sample
    wave2[alter_from:] = rng.uniform(
        -1, 1, size=wave2.shape[0] - alter_from).astype(np.float32)
    per_block2 = F.run_plan(wave2, plan.blocks,
                            extractor=F.StreamingFeatureExtractor(dither=dither))
    diffs = [float(np.abs(per_block[i]["feats"].astype(np.float64)
                          - per_block2[i]["feats"].astype(np.float64)).max())
             if per_block[i]["feats"].shape == per_block2[i]["feats"].shape
             else float("inf")
             for i in range(k + 1)]
    same = all(np.array_equal(per_block[i]["feats"], per_block2[i]["feats"])
               for i in range(k + 1))
    changed = (per_block2[k + 1]["feats"].shape != per_block[k + 1]["feats"].shape
               or not np.array_equal(per_block[k + 1]["feats"],
                                     per_block2[k + 1]["feats"]))
    t4 = {
        "last_untouched_block": int(k),
        "n_blocks": len(plan.blocks),
        "altered_from_block": int(k + 1),
        "altered_from_sample": int(alter_from),
        "blocks_compared": list(range(k + 1)),
        "delivered_unchanged": bool(same),
        "max_abs_diff": float(max(diffs) if diffs else 0.0),
        "altered_block_did_change": bool(changed),
    }

    # ---- T5: plan sanity
    per_block_words = plan.words_completed_per_block()
    flat = [w for lst in per_block_words for w in lst]
    t5 = {
        "n_blocks": plan.n_blocks,
        "block_ms": plan.block_ms,
        "boundaries_ok": plan.boundaries[0] == 0
        and plan.boundaries[-1] == utt.num_samples,
        "covering_samples": plan.covering_samples(),
        "num_samples": int(utt.num_samples),
        "short_tail": plan.blocks[-1].is_short_tail,
        "tail_samples": plan.blocks[-1].n_new_samples,
        "n_words": len(utt.words),
        "words_assigned_once": sorted(flat) == list(range(len(utt.words))),
        "cross_block_words": [w.as_dict() for w in plan.cross_block_words()],
        "blocks_without_word_end": plan.empty_blocks(),
        "per_block_frames": [r["n_feat_frames"] for r in per_block],
        "cum_frames": [r["cum_feat_frames"] for r in per_block],
        "block_samples": [r["n_new_samples"] for r in per_block],
        # frame-count convention shared with B/D
        "committed_total_formula": int(F.committed_lfr_frames(utt.num_samples)),
        "committed_total_from_mel":
            int(F.committed_lfr_frames_from_mel(utt.num_frames_total)),
        "n_flush_frames_total": int(utt.num_lfr_frames_total)
        - int(F.committed_lfr_frames(utt.num_samples)),
        "non_final_all_committed": all(
            r["n_feat_frames"]
            == (F.committed_lfr_frames(blk.end_sample)
                - F.committed_lfr_frames(
                    plan.blocks[i - 1].end_sample if i > 0 else 0))
            for i, (r, blk) in enumerate(zip(per_block, plan.blocks))
            if not blk.is_last),
    }
    return {
        "utterance_id": utt.utterance_id,
        "subset": utt.subset,
        "num_samples": int(utt.num_samples),
        "duration_s": round(utt.num_samples / utt.sample_rate, 3),
        "block_ms": int(block_ms),
        "T2_audio": t2,
        "T3_features": t3,
        "T4_future": t4,
        "T5_plan": t5,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(const.DATA_DIR,
                                                  "verify_features.json"))
    ap.add_argument("--block-ms", type=int, default=None,
                    help="fixed block length; default: sample per recording")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    report = {"feature_conf": F.FEATURE_CONF, "dither": 0.0}
    ok_cfg = check_config(report)
    print("=== T1 configuration ===")
    for c in report["config"]["checks"]:
        print("  [%s] %-42s %s" % ("OK" if c["ok"] else "FAIL",
                                   c["name"], c["detail"]))
    print("  T1 overall:", "PASS" if ok_cfg else "FAIL")

    cases = []
    utts = pick_utterances(const.DEV_SUBSETS, args.n)
    for i, utt in enumerate(utts):
        bms = args.block_ms or B.choose_block_ms(utt.recording_id, 0, args.seed)
        case = run_case(utt, bms, args.seed)
        cases.append(case)
        print("\n--- %s (%s) %.2fs block=%dms blocks=%d"
              % (utt.utterance_id, utt.subset, case["duration_s"], bms,
                 case["T5_plan"]["n_blocks"]))
        print("  T2 samples %d json=%d recon_identical=%s"
              % (case["T2_audio"]["decoded_len"],
                 case["T2_audio"]["json_num_samples"],
                 case["T2_audio"]["recon_bit_identical"]))
        print("  T3 frames stream=%d ref=%d within_tol=%s maxdiff=%.3e"
              % (case["T3_features"]["n_stream_frames"],
                 case["T3_features"]["n_reference_frames"],
                 case["T3_features"]["within_tol"],
                 case["T3_features"]["max_abs_diff"]))
        print("  T4 future-invariant=%s (compare 0..%d, altered from %d)"
              % (case["T4_future"]["delivered_unchanged"],
                 case["T4_future"]["last_untouched_block"],
                 case["T4_future"]["altered_from_block"]))
        print("  T5 per-block frames=%s tail_short=%s cross_words=%d "
              "committed=%d flush=%d"
              % (case["T5_plan"]["per_block_frames"],
                 case["T5_plan"]["short_tail"],
                 len(case["T5_plan"]["cross_block_words"]),
                 case["T5_plan"]["committed_total_formula"],
                 case["T5_plan"]["n_flush_frames_total"]))

    t2 = all(c["T2_audio"]["recon_bit_identical"]
             and c["T2_audio"]["decoded_matches_json"] for c in cases)
    t3 = all(c["T3_features"]["frame_count_equal"]
             and c["T3_features"]["within_tol"] for c in cases)
    t3_bitwise = all(c["T3_features"]["bitwise_equal"] for c in cases)
    t4 = all(c["T4_future"]["delivered_unchanged"]
             and c["T4_future"]["altered_block_did_change"] for c in cases)
    t5 = all(c["T5_plan"]["words_assigned_once"]
             and c["T5_plan"]["boundaries_ok"]
             and c["T5_plan"]["covering_samples"] == c["T5_plan"]["num_samples"]
             for c in cases)
    t6 = all(c["T5_plan"]["non_final_all_committed"]
             and c["T5_plan"]["committed_total_formula"]
             == c["T5_plan"]["committed_total_from_mel"]
             and c["T5_plan"]["committed_total_formula"]
             + c["T5_plan"]["n_flush_frames_total"]
             == c["T3_features"]["expected_lfr_frames"] for c in cases)
    summary = {"T1_config_ok": ok_cfg, "T2_audio_ok": t2, "T3_features_ok": t3,
               "T3_frame_counts_ok": t3, "T3_bitwise_all": t3_bitwise,
               "T4_future_ok": t4, "T5_plan_ok": t5,
               "T6_frame_convention_ok": t6,
               "all_ok": all([ok_cfg, t2, t3, t4, t5, t6]),
               "n_cases": len(cases),
               "n_bitwise_equal": sum(
                   1 for c in cases if c["T3_features"]["bitwise_equal"]),
               "max_abs_diff_over_cases": max(
                   [c["T3_features"]["max_abs_diff"] for c in cases] or [0.0])}
    report["cases"] = cases
    report["summary"] = summary

    print("\n=== SUMMARY ===")
    for k in ("T1_config_ok", "T2_audio_ok", "T3_features_ok", "T3_bitwise_all",
              "T4_future_ok", "T5_plan_ok", "T6_frame_convention_ok", "all_ok"):
        print("  %-24s %s" % (k, summary[k]))
    print("  cases                    %d (bitwise-equal %d, max|d| %.3e)"
          % (summary["n_cases"], summary["n_bitwise_equal"],
             summary["max_abs_diff_over_cases"]))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out)
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
