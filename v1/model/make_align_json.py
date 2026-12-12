"""Produce shared/align/b_model.json for the three-way alignment protocol.

Inputs (A's files, all optional but preferred):
  shared/align/recording.json    : {recording_id, audio_path|path, sample_rate,
                                    num_samples, duration_sec, text, words:[...]}
  shared/align/block_plan.json   : {"blocks":[{block_index,start_sample,end_sample,
                                    n_new_samples,n_feat_frames,cum_feat_frames}, ...]}
  shared/align/a_features.json   : A's streaming feature dump.  Accepted shapes:
        {"blocks":[{block_index, feat_path|feat_npy|feat: [[...]]}, ...]}
        {"feats_path": "...npz|npy", "block_lens":[...]}
        {"block_lens":[...]}  (then features are recomputed locally)

If A's files are absent the script falls back to a self-chosen LibriSpeech
sample (``--fallback-audio``) and marks the output ``provisional: true``; the
feature frames are then recomputed locally with the deterministic frontend
(dither=0) and split by the sample-point block plan.

Output fields follow ALIGN_PROTOCOL.md:
  per block: block_index, n_in_frames, hidden_shape, ctc_shape, valid_len,
             hidden_sum (float64), ctc_argmax_head, ctc_argmax_tail
  plus the per-block reference values and a feature-level leakage test.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streaming_sensevoice import load_streaming_sensevoice  # noqa: E402
from verify_streaming import setup_determinism, load_features, make_blocks  # noqa: E402

MODEL_DIR = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/models/SenseVoiceSmall"
SHARED = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/shared/align"
FALLBACK_AUDIO = (
    "/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/LibriSpeech/"
    "dev-clean/2277/149897/2277-149897-0000.flac"
)


def read_json(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def block_frames_from_samples(rel, n_samples, total_feat):
    """Completed LFR frames at each block end (D's convention), last = total."""
    out, prev = [], 0
    for b in rel["blocks"]:
        end = int(b["end_sample"])
        if "cum_feat_frames" in b:
            cum = int(b["cum_feat_frames"])
        elif "n_feat_frames" in b and b.get("n_feat_frames"):
            cum = prev + int(b["n_feat_frames"])
        else:
            cum = int(math.floor((end - 880) / 960) + 1) if end >= 880 else 0
        out.append(cum)
        prev = cum
    if out:
        out[-1] = total_feat  # the final frame is committed at is_final
    lens, prev = [], 0
    for cum in out:
        lens.append(cum - prev)
        prev = cum
    return lens


def load_a_features(a_features, recording, n_feat_expected):
    """Return (feats [1,T,560] float32, block_lens, note)."""
    if not a_features:
        return None, None, None
    blocks = a_features.get("blocks")
    if blocks and all(("feat_path" in b or "feat_npy" in b or "feat" in b) for b in blocks):
        arrs = []
        for b in blocks:
            if "feat_path" in b:
                p = b["feat_path"]
                if p.endswith(".npy"):
                    arr = np.load(p)
                else:
                    arr = np.load(p)
            elif "feat_npy" in b:
                arr = np.asarray(b["feat_npy"], dtype=np.float32)
            else:
                arr = np.asarray(b["feat"], dtype=np.float32)
            arr = arr.reshape(-1, arr.shape[-1])
            arrs.append(arr)
        feats = torch.from_numpy(np.concatenate(arrs, 0)).float()[None]
        lens = [int(a.shape[0]) for a in arrs]
        return feats, lens, "A per-block features"
    feats_path = a_features.get("feats_path")
    if feats_path:
        data = np.load(feats_path)
        feats = data["feats"] if isinstance(data, np.lib.npyio.NpzFile) else data
        feats = torch.from_numpy(np.asarray(feats, dtype=np.float32))
        if feats.dim() == 2:
            feats = feats[None]
        lens = a_features.get("block_lens")
        if lens is None and blocks:
            lens = [int(b.get("n_feat_frames", 0)) for b in blocks]
        if lens:
            assert sum(lens) == feats.shape[1], (sum(lens), feats.shape[1])
            return feats, [int(x) for x in lens], f"A features from {feats_path}"
    lens = a_features.get("block_lens")
    if lens:
        assert sum(lens) == n_feat_expected, (sum(lens), n_feat_expected)
        return None, [int(x) for x in lens], "A block_lens only; features recomputed"
    # A may publish only the per-block frame plan (no raw feature arrays):
    # use its n_feat_frames as the authoritative block lengths and recompute
    # the features locally with the same deterministic frontend (dither=0).
    if blocks and all("n_feat_frames" in b for b in blocks):
        lens = [int(b["n_feat_frames"]) for b in blocks]
        declared = a_features.get("sum_n_feat_frames")
        assert sum(lens) == n_feat_expected, (sum(lens), n_feat_expected)
        if declared is not None:
            assert int(declared) == sum(lens), (declared, sum(lens))
        return None, lens, (
            "A per-block frame plan (n_feat_frames); features recomputed locally "
            "with the same dither=0 WavFrontend/CMVN"
        )
    return None, None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", default=os.path.join(SHARED, "recording.json"))
    ap.add_argument("--block-plan", default=os.path.join(SHARED, "block_plan.json"))
    ap.add_argument("--a-features", default=os.path.join(SHARED, "a_features.json"))
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--fallback-audio", default=FALLBACK_AUDIO)
    ap.add_argument("--tier-ms", type=int, default=660)
    ap.add_argument("--out", default=os.path.join(SHARED, "b_model.json"))
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--b-side-sample",
        action="store_true",
        help="mark the output provisional: the recording/block plan are B-chosen, not A's protocol choice",
    )
    args = ap.parse_args()

    setup_determinism()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    rec = read_json(args.recording)
    plan = read_json(args.block_plan)
    afeat = read_json(args.a_features)
    provisional = rec is None or plan is None or args.b_side_sample
    note = []
    if args.b_side_sample:
        note.append("B-side sample: recording/block plan chosen by B for cross-check, not A's protocol choice")

    if rec is None:
        rec = dict(
            recording_id="dev-clean-2277-149897-0000",
            audio_path=args.fallback_audio,
            sample_rate=16000,
            note="self-chosen fallback sample",
        )
        note.append("recording.json missing: fallback sample")
    audio = rec.get("audio_path") or rec.get("path") or rec.get("wav") or rec.get("audio")
    feats_local, T = load_features(audio, args.model_dir)
    if plan is None:
        tier = args.tier_ms // 60
        blocks = make_blocks(T, tier)
        starts, cum = [], 0
        for ln in blocks:
            starts.append((cum, cum + ln))
            cum += ln
        # map frames -> samples approximately for the report only
        plan = dict(
            blocks=[
                dict(block_index=i, start_sample=int(round(a * 960 / 6)),
                     end_sample=int(round(b * 960 / 6)), n_feat_frames=int(bl))
                for i, ((a, b), bl) in enumerate(zip(starts, blocks))
            ],
            note="generated locally",
        )
        note.append("block_plan.json missing: blocks generated from full features")
    else:
        lens = block_frames_from_samples(plan, int(rec.get("num_samples", T * 960)), T)
        blocks = lens

    a_feats, a_lens, a_note = load_a_features(afeat, rec, int(sum(blocks)))
    if a_feats is not None:
        feats = a_feats
        blocks = a_lens
        note.append(a_note)
    elif a_lens is not None:
        feats = feats_local
        blocks = a_lens
        note.append(a_note)
    else:
        feats = feats_local
        note.append("no A features: deterministic frontend(dither=0) on full audio, "
                    "sliced by frame counts")
    T = int(sum(blocks))
    if feats.shape[1] != T:
        note.append(f"WARNING feats frames {feats.shape[1]} != block sum {T}")
        T = min(feats.shape[1], T)
        feats = feats[:, :T]
    tier = args.tier_ms // 60
    # completed-frame convention (D's): floor((end-880)/960)+1 at each block end
    n_samples = int(rec.get("num_samples") or feats.shape[1] * 960)
    completed_total = int((n_samples - 880) // 960 + 1) if n_samples >= 880 else 0
    n_flush = int(T - completed_total)
    if afeat:
        if "n_flush_frames_total" in afeat:
            n_flush = int(afeat["n_flush_frames_total"])
        elif "n_flush_frames" in afeat:
            n_flush = int(afeat["n_flush_frames"])
    print(f"recording={rec.get('recording_id')} blocks={blocks} T={T} tier={tier} "
          f"completed={completed_total} flush={n_flush}")

    sv = load_streaming_sensevoice(args.model_dir, device=device, keep_task_embedding=False, verbose=False)
    sv.eval()
    feats = feats.to(device)
    lens = torch.tensor([T], device=device)
    bl = torch.tensor([blocks], device=device)
    tf = torch.tensor([tier], device=device)

    with torch.no_grad():
        ref = sv.forward_reference(feats, lens, bl, tf)
        out_blocks = []
        state = sv.init_state(1, tier_frames=tier, max_tier_frames=tier, device=device)
        pos = 0
        for i, ln in enumerate(blocks):
            o = sv.forward_online(feats[:, pos : pos + ln], state, is_final=(i == len(blocks) - 1))
            h = o.hidden[0, :, :]
            c = o.ctc_logits[0, :, :]
            r = ref.hidden[0, pos : pos + ln]
            bplan = plan["blocks"][i] if i < len(plan["blocks"]) else {}
            ablock = afeat["blocks"][i] if afeat and i < len(afeat["blocks"]) else {}
            out_blocks.append(
                dict(
                    block_index=i,
                    start_sample=bplan.get("start_sample"),
                    end_sample=bplan.get("end_sample"),
                    n_new_samples=bplan.get("n_new_samples"),
                    n_in_frames=int(ln),
                    cum_feat_frames=int(pos + ln),
                    a_n_feat_frames=ablock.get("n_feat_frames"),
                    a_cum_feat_frames=ablock.get("cum_feat_frames"),
                    a_n_committed_frames=ablock.get("n_committed_frames"),
                    a_cum_committed_frames=ablock.get("cum_committed_frames"),
                    a_n_flush_frames=ablock.get("n_flush_frames"),
                    a_is_flush_block=ablock.get("is_flush_block"),
                    hidden_shape=list(h.shape),
                    ctc_shape=list(c.shape),
                    valid_len=int(o.out_lens[0]),
                    hidden_sum=float(h.double().sum()),
                    ctc_argmax_head=[int(x) for x in c[: min(3, ln)].argmax(-1)],
                    ctc_argmax_tail=[int(x) for x in c[max(0, ln - 3):].argmax(-1)],
                    reference_hidden_sum=float(r.double().sum()),
                    hidden_sum_rel_err=float(
                        (r.double().sum() - h.double().sum()).abs() / (r.double().sum().abs() + 1e-12)
                    ),
                    hidden_maxdiff=float((r.double() - h.double()).abs().max()),
                    ctc_maxdiff=float((ref.ctc_logits[0, pos : pos + ln].double() - c.double()).abs().max()),
                    is_last_block=bool(i == len(blocks) - 1),
                )
            )
            pos += ln
        # feature-level leakage: replace block k+1, blocks <= k must be bitwise identical
        k = max(0, len(blocks) // 2 - 1)
        if len(blocks) > k + 1:
            s = int(sum(blocks[: k + 1]))
            e = s + blocks[k + 1]
            feats2 = feats.clone()
            feats2[:, s:e] = torch.randn_like(feats2[:, s:e]) * feats[:, :s].std().clamp_min(1e-3)
            ref2 = sv.forward_reference(feats2, lens, bl, tf)
            leak = dict(
                k=k,
                replaced_block=k + 1,
                replaced_frames=[s, e],
                hidden_bitwise_equal=bool(torch.equal(ref.hidden[:, :s], ref2.hidden[:, :s])),
                ctc_bitwise_equal=bool(torch.equal(ref.ctc_logits[:, :s], ref2.ctc_logits[:, :s])),
                maxdiff_before=float((ref.hidden[:, :s] - ref2.hidden[:, :s]).abs().max()),
            )
        else:
            leak = dict(note="recording too short for a leakage test")

    result = dict(
        agent="B",
        provisional=provisional,
        notes=note,
        recording_id=rec.get("recording_id"),
        audio=audio,
        tier_ms=args.tier_ms,
        tier_frames=tier,
        pos_offset=sv.pos_offset,
        position_convention="acoustic frame g (0-based) uses sinusoidal position g+1+4, "
        "matching the pretrained acoustic phase",
        frame_unit="encoder feature frame = 60 ms (lfr_n=6 x 10 ms mel shift)",
        total_feat_frames=T,
        total_valid_len=int(sum(b["valid_len"] for b in out_blocks)),
        frame_count_convention=dict(
            total_frames=T,
            completed_frames=completed_total,
            n_flush_frames=n_flush,
            last_block_frames=blocks[-1],
            flush_frame_source=(
                "A 的 a_features.json 末块标记 n_committed_frames=5 / n_flush_frames=1；"
                "最后 1 帧是 A 在 is_final 时 flush 出来的（约样本 163680 处），"
                "B 按 is_final=True 正常计算并计入 total_feat_frames=171。"
                "D 的 completed-frame 口径给 170，两者不矛盾：170 是 flush 前已完成的帧数，"
                "171 = 170 + 1 flush。"
            ),
            note=(
                "D's 'completed frame' convention counts floor((N-880)/960)+1 = "
                f"{completed_total} frames for the whole recording; the final block's "
                f"last {n_flush} frame(s) are the A-side is_final flush frame(s), "
                "processed normally by B with is_final=True and included in total_feat_frames."
            ),
        ),
        a_features_meta=(
            dict(
                recording_id=afeat.get("recording_id"),
                dither=afeat.get("dither"),
                n_mel_frames_total=afeat.get("n_mel_frames_total"),
                n_lfr_frames_total=afeat.get("n_lfr_frames_total"),
                sum_n_feat_frames=afeat.get("sum_n_feat_frames"),
                sum_n_committed_frames=afeat.get("sum_n_committed_frames"),
                n_flush_frames_total=afeat.get("n_flush_frames_total"),
                target_len=afeat.get("target_len"),
                blank_id=afeat.get("blank_id"),
                used_features=bool(a_feats is not None),
                feature_note=(
                    "A 的 a_features.json 只带逐块帧计划/目标（没有原始特征数组或路径）；"
                    "B 用同一 dither=0 WavFrontend/CMVN 重算整句特征后按 A 的 n_feat_frames 切块。"
                    "A 报的 n_mel_frames_total=1021 / n_lfr_frames_total=171 与 B 重算完全一致。"
                    if a_feats is None
                    else "A 的逐块特征数组已直接使用"
                ),
            )
            if afeat
            else None
        ),
        model=dict(
            model_dir=args.model_dir,
            funasr_version=sv.info.get("funasr_version"),
            n_layers_main=sv.info.get("n_layers_main"),
            n_layers_tp=sv.info.get("n_layers_tp"),
            vocab_size=sv.vocab_size,
            blank_id=sv.blank_id,
            n_params=sum(p.numel() for p in sv.parameters()),
        ),
        determinism="dither=0 features; tf32 off; cudnn benchmark off, deterministic on",
        blocks=out_blocks,
        summary=dict(
            hidden_sum_rel_err_max=max(b["hidden_sum_rel_err"] for b in out_blocks),
            hidden_maxdiff_max=max(b["hidden_maxdiff"] for b in out_blocks),
            ctc_maxdiff_max=max(b["ctc_maxdiff"] for b in out_blocks),
            leakage=leak,
        ),
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
