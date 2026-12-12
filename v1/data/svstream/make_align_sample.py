#!/usr/bin/env python
"""Pick the three-way alignment recording and emit the A-side alignment files.

Writes, under ``shared/align/``:

  recording.json    the fixed recording (id, path, sample rate, samples,
                    duration, transcript, words with ms boundaries)
  block_plan.json   660 ms block plan in original sample indices
  a_features.json   per-block n_new_samples / n_feat_frames / cum_feat_frames
                    plus the whole-sentence CTC target_token_ids

Selection criteria (per shared/ALIGN_PROTOCOL.md):
  * duration 5-12 s
  * at least one word crossing a 660 ms block boundary
  * duration not an exact multiple of the block length -> short tail block

Usage:
    python make_align_sample.py [--block-ms 660] [--subset dev-clean]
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


def score_candidate(utt, block_ms):
    """Return a quality score for the alignment recording, or None."""
    seconds = utt.num_samples / utt.sample_rate
    if not (5.0 <= seconds <= 12.0):
        return None
    plan = B.plan_blocks(utt.num_samples, block_ms, words=utt.words,
                         recording_id=utt.recording_id)
    if not plan.blocks[-1].is_short_tail:
        return None
    cross = plan.cross_block_words()
    if not cross:
        return None
    # prefer a long word that clearly straddles a boundary, and a tail that is
    # neither tiny nor nearly a full block
    longest = max(w.end_sample - w.start_sample for w in cross)
    tail = plan.blocks[-1].n_new_samples
    block_samples = B.block_ms_to_samples(block_ms)
    tail_frac = tail / block_samples
    return {
        "n_blocks": plan.n_blocks,
        "n_cross": len(cross),
        "longest_cross_samples": int(longest),
        "tail_frac": round(tail_frac, 3),
        "score": (2.0 * min(longest / block_samples, 1.0)
                  + 0.5 * min(len(cross), 3)
                  + 1.0 - abs(tail_frac - 0.5) * 2),
    }


def pick(subset, block_ms, limit=20000):
    best = None
    seen = 0
    for utt in M.iter_split(subset):
        seen += 1
        if seen > limit:
            break
        s = score_candidate(utt, block_ms)
        if s is None:
            continue
        if best is None or s["score"] > best[1]["score"]:
            best = (utt, s)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--block-ms", type=int, default=const_align_block())
    ap.add_argument("--subset", default="dev-clean")
    ap.add_argument("--out-dir", default=const_align_dir())
    ap.add_argument("--limit", type=int, default=20000)
    args = ap.parse_args(argv)

    picked = pick(args.subset, args.block_ms, args.limit)
    if picked is None:
        print("no candidate found in %s" % args.subset)
        return 1
    utt, s = picked
    print("picked %s (%s) %.3fs blocks=%d cross=%d longest_cross=%d tail_frac=%.3f"
          % (utt.utterance_id, utt.subset, utt.num_samples / utt.sample_rate,
             s["n_blocks"], s["n_cross"], s["longest_cross_samples"],
             s["tail_frac"]))

    wave, sr = M.read_utterance_audio(utt)
    assert sr == const.SAMPLE_RATE, sr
    if int(wave.shape[0]) != int(utt.num_samples):
        print("WARN decoded length %d != json num_samples %d"
              % (wave.shape[0], utt.num_samples))

    plan = B.plan_blocks(utt.num_samples, args.block_ms, words=utt.words,
                         recording_id=utt.recording_id, seed=0, epoch=0)
    ex = F.StreamingFeatureExtractor(dither=0.0)
    per_block = F.run_plan(wave, plan.blocks, extractor=ex)
    tg = T.tokenize_utterance(utt)

    os.makedirs(args.out_dir, exist_ok=True)

    # ------------------------------------------------------ recording.json
    recording = {
        "recording_id": utt.recording_id,
        "utterance_id": utt.utterance_id,
        "subset": utt.subset,
        "audio_path": utt.audio_path,
        "audio_relpath": utt.audio,
        "audio_root": const.AUDIO_ROOT,
        "sample_rate": int(utt.sample_rate),
        "num_samples": int(utt.num_samples),
        "duration_ms": int(utt.duration_ms),
        "duration_s": round(utt.num_samples / utt.sample_rate, 6),
        "channels": 1,
        "transcript": utt.transcript,
        "transcript_unified": T.unify_case(utt.transcript),
        "n_words": len(utt.words),
        "words": [{"index": i, "word": w.word, "start_ms": w.start_ms,
                   "end_ms": w.end_ms,
                   "start_sample": w.start_sample, "end_sample": w.end_sample}
                  for i, w in enumerate(utt.words)],
        "selected_by": "agent-a",
        "selection_criteria": {
            "duration_s": [5.0, 12.0],
            "block_ms": int(args.block_ms),
            "requires_cross_block_word": True,
            "requires_short_tail": True,
        },
        "selection_stats": s,
        "feature_conf": F.FEATURE_CONF,
        "tokenizer": {
            "bpe_model": const.MODEL_BPE,
            "tokens_json": const.MODEL_TOKENS,
            "vocab_size": len(T.load_token_list(const.MODEL_TOKENS)),
            "blank_id": T.CTC_BLANK_ID,
            "unify_case": "lower",
        },
    }
    _dump(os.path.join(args.out_dir, "recording.json"), recording)

    # ------------------------------------------------------ block_plan.json
    block_plan = {
        "recording_id": utt.recording_id,
        "block_ms": int(args.block_ms),
        "block_samples": B.block_ms_to_samples(args.block_ms),
        "sample_rate": int(const.SAMPLE_RATE),
        "num_samples": int(utt.num_samples),
        "n_blocks": plan.n_blocks,
        "boundary_convention": "[start_sample, end_sample) on the original waveform",
        "tail_rule": "last block is the remainder; short tail when num_samples "
                     "is not a multiple of block_samples",
        "is_short_tail": plan.blocks[-1].is_short_tail,
        "tail_samples": plan.blocks[-1].n_new_samples,
        "blocks": [b.as_dict() for b in plan.blocks],
        "words": [w.as_dict() for w in plan.words],
        "words_completed_per_block": plan.words_completed_per_block(),
        "cross_block_word_indices": [w.word_index for w in plan.cross_block_words()],
        "blocks_without_word_end": plan.empty_blocks(),
        "seed": 0,
        "epoch": 0,
        "generated_by": "agent-a/svstream.blocks.plan_blocks",
    }
    _dump(os.path.join(args.out_dir, "block_plan.json"), block_plan)

    # ------------------------------------------------------ a_features.json
    blocks_out = []
    for r, blk in zip(per_block, plan.blocks):
        completed = plan.words_in_block(blk.index)
        blocks_out.append({
            "block_index": int(blk.index),
            "start_sample": int(blk.start_sample),
            "end_sample": int(blk.end_sample),
            "n_new_samples": int(blk.end_sample - blk.start_sample),
            "n_feat_frames": int(r["n_feat_frames"]),
            "cum_feat_frames": int(r["cum_feat_frames"]),
            "n_mel_frames_total_after_block": int(ex_frames_after(plan, blk.index)),
            "words_completed": [w.word for w in completed],
            "words_completed_indices": [w.word_index for w in completed],
            "is_last": bool(blk.is_last),
            "is_short_tail": bool(blk.is_short_tail),
        })
    a_features = {
        "recording_id": utt.recording_id,
        "block_ms": int(args.block_ms),
        "num_samples": int(utt.num_samples),
        "n_blocks": plan.n_blocks,
        "dither": 0.0,
        "feature_conf": F.FEATURE_CONF,
        "frame_len_samples": F.FRAME_LEN,
        "frame_shift_samples": F.FRAME_SHIFT,
        "lfr_m": F.LFR_M,
        "lfr_n": F.LFR_N,
        "feat_dim": F.FEAT_DIM,
        "n_mel_frames_total": int(utt.num_frames_total),
        "n_lfr_frames_total": int(utt.num_lfr_frames_total),
        "blocks": blocks_out,
        "sum_n_feat_frames": int(sum(b["n_feat_frames"] for b in blocks_out)),
        "target_token_ids": list(tg.ids),
        "target_tokens": list(tg.pieces),
        "target_len": tg.length,
        "target_text_unified": tg.text,
        "blank_id": T.CTC_BLANK_ID,
        "word_token_spans": [None if s is None else [int(s[0]), int(s[1])]
                             for s in tg.word_token_spans],
        "target_token_ids_per_block": [
            tg.token_ids_for_words(plan.words_completed_per_block()[blk.index])
            for blk in plan.blocks
        ],
        "sanity": {
            "cum_last_equals_total": int(blocks_out[-1]["cum_feat_frames"])
            == int(utt.num_lfr_frames_total),
            "sum_equals_total": int(a_features_sum(blocks_out))
            == int(utt.num_lfr_frames_total),
            "frame_count_formula": "mel = 1+(N-400)//160 ; lfr = ceil(mel/6) ; "
                                   "committed (non-final) lfr = floor((N-880)/960)+1",
        },
        "generated_by": "agent-a/make_align_sample.py",
    }
    _dump(os.path.join(args.out_dir, "a_features.json"), a_features)

    # ------------------------------------------------------------- console
    print()
    print("block  start   end     n_new  n_feat  cum   words_completed")
    for b in blocks_out:
        print("%5d %7d %7d %6d %6d %5d   %s"
              % (b["block_index"], b["start_sample"], b["end_sample"],
                 b["n_new_samples"], b["n_feat_frames"], b["cum_feat_frames"],
                 ",".join(b["words_completed"]) or "-"))
    print()
    print("mel frames total   = %d" % utt.num_frames_total)
    print("LFR frames total   = %d" % utt.num_lfr_frames_total)
    print("sum n_feat_frames  = %d" % a_features["sum_n_feat_frames"])
    print("target token len   = %d" % tg.length)
    print("target token_ids   = %s" % (list(tg.ids)[:40],))
    print("cross-block words  = %s"
          % [(w.word, w.start_sample, w.end_sample)
             for w in plan.cross_block_words()])
    print("wrote:", args.out_dir + "/{recording,block_plan,a_features}.json")
    return 0


def a_features_sum(blocks_out):
    return sum(b["n_feat_frames"] for b in blocks_out)


def ex_frames_after(plan, block_index):
    """fbank (mel) frames available after this block."""
    return F.num_frames_for_samples(plan.blocks[block_index].end_sample)


def const_align_block():
    return B.ALIGN_BLOCK_MS


def const_align_dir():
    return const.ALIGN_DIR


def _dump(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with io.open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print("wrote %s (%d bytes)" % (path, os.path.getsize(path)))


if __name__ == "__main__":
    sys.exit(main())
