#!/usr/bin/env python3
"""End-to-end *per-block* streaming inference for the fine-tuned SenseVoice front-end.

One command, truly incremental:

    python infer_stream.py --audio <wav/flac> --block-ms 660 \
        [--ckpt <finetuned.pt>] [--tier-switch 300,960,660] [--out result.json]

For every block the pipeline is

    new raw samples
      -> A's streaming frontend (svstream.features.StreamingFeatureExtractor,
         dither=0.0) -> only the *new* 60 ms LFR frames
      -> sv.forward_online(feats_new, state, is_final=...)  # cached encoder
      -> new hidden / CTC logits
      -> incremental CTC greedy: carry the run-length/blank state across blocks
         (equivalent to unique_consecutive over the whole frame sequence)

No whole-utterance forward is used as a shortcut.  Every emitted token is
reported with the block it was committed in and the earliest wall-clock audio
time at which that block (and therefore the token) could be emitted.

Output JSON:
  transcript / transcript_normalized,
  tokens[]  (token_id, piece, block_index, frame_index, frame_end_ms, commit_ms),
  per_block[] (valid frames, frames, CTC-committed tokens, timings),
  timing    (RTF, per-block ms).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# resolve project layout: <root>/{model,data,models,shared}
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_MODEL_DIR = os.path.join(ROOT, "models", "SenseVoiceSmall")
DEFAULT_CKPT = os.path.join(ROOT, "train", "runs", "pilot1g_5k_lr1e4", "best.pt")
for _p in (HERE, os.path.join(ROOT, "data")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from streaming_sensevoice import load_streaming_sensevoice  # noqa: E402
import svstream.features as Feat  # noqa: E402
import svstream.blocks as Blocks  # noqa: E402

SAMPLE_RATE = 16000
BLANK_ID = 0
TIER_MS_CHOICES = tuple(range(300, 961, 60))  # 300, 360, ..., 960


# ---------------------------------------------------------------------------
# audio / plan / model helpers
# ---------------------------------------------------------------------------
def read_audio(path: str):
    """Read mono float32 at 16 kHz ([-1, 1])."""
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.ascontiguousarray(wav, dtype=np.float32)
    if sr != SAMPLE_RATE:
        import torchaudio.functional as AF

        wav = AF.resample(torch.from_numpy(wav), sr, SAMPLE_RATE).numpy().astype(np.float32)
        sr = SAMPLE_RATE
    return wav, sr


def parse_tier_switch(spec: str | None):
    if not spec:
        return None
    tiers = [int(x) for x in spec.replace(" ", "").split(",") if x]
    if not tiers:
        raise ValueError("--tier-switch must contain at least one value")
    for ms in tiers:
        if ms not in TIER_MS_CHOICES:
            raise ValueError(
                f"--tier-switch values must be 60*k ms in [300,960], got {ms}; "
                f"valid: {TIER_MS_CHOICES}"
            )
    return tiers


def make_plan(num_samples: int, block_ms: int, tier_switch: list[int] | None) -> list[dict]:
    """Block plan in original samples.

    Fixed ``--block-ms`` uses A's ``svstream.blocks.plan_blocks`` (identical to
    the eval block plan).  ``--tier-switch`` cycles the given tier list block by
    block (300,960,660,300,...), last block = remainder, same boundary rule.
    """
    if tier_switch is None:
        plan = Blocks.plan_blocks(num_samples, block_ms)
        out = []
        for b in plan.blocks:
            out.append(
                dict(
                    block_index=b.index,
                    start_sample=b.start_sample,
                    end_sample=b.end_sample,
                    n_new_samples=b.end_sample - b.start_sample,
                    block_ms=int(b.block_ms),
                    tier_frames=int(b.block_ms) // 60,
                )
            )
        return out

    bounds = [0]
    tiers_used = []
    i = 0
    while bounds[-1] < num_samples:
        ms = tier_switch[i % len(tier_switch)]
        nxt = bounds[-1] + ms * (SAMPLE_RATE // 1000)
        if nxt >= num_samples:
            tiers_used.append(ms)
            break
        bounds.append(nxt)
        tiers_used.append(ms)
        i += 1
    bounds.append(num_samples)
    out = []
    for j in range(len(bounds) - 1):
        ms = tiers_used[j] if j < len(tiers_used) else tier_switch[-1]
        out.append(
            dict(
                block_index=j,
                start_sample=bounds[j],
                end_sample=bounds[j + 1],
                n_new_samples=bounds[j + 1] - bounds[j],
                block_ms=int(ms),
                tier_frames=int(ms) // 60,
            )
        )
    return out


def decode_ids(sp, ids: list[int]) -> str:
    return sp.decode([int(i) for i in ids]) if ids else ""


def normalize_text(text: str) -> str:
    """Same rule as eval/lib/textnorm.normalize (D's scoring convention)."""
    import re

    text = re.sub(r"<\|[^|<>]*\|>", " ", text or "")
    text = text.upper().replace("-", " ").replace("/", " ")
    text = re.sub(r"[^A-Z ]+", "", text)
    return " ".join(text.split())


def load_model(model_dir: str, device: str, ckpt: str | None, verbose: bool = True):
    """Load base model; optionally a C-style training checkpoint.

    C's checkpoint is ``{"model": state_dict, ...}`` where the task-query
    embedding (``embed.weight``) was intentionally removed.  We load into a
    model that still has that table, so the missing set must be exactly
    ``{"embed.weight"}``; anything else is an error.
    """
    keep_embed = ckpt is not None
    sv = load_streaming_sensevoice(
        model_dir, device=device, keep_task_embedding=keep_embed, verbose=False
    )
    info = dict(
        model_dir=os.path.abspath(model_dir),
        pos_offset=sv.pos_offset,
        n_params=sum(p.numel() for p in sv.parameters()),
        checkpoint=os.path.abspath(ckpt) if ckpt else None,
    )
    if ckpt:
        obj = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = obj.get("model") if isinstance(obj, dict) and isinstance(obj.get("model"), dict) else obj
        clean = {}
        for k, v in sd.items():
            k = k[7:] if k.startswith("module.") else k
            if k.startswith("model.") and k[6:].startswith(("encoder.", "ctc.", "embed.")):
                k = k[6:]
            clean[k] = v
        missing, unexpected = sv.model.load_state_dict(clean, strict=False)
        missing = set(missing)
        if missing != {"embed.weight"}:
            raise RuntimeError(
                f"checkpoint load missing set {sorted(missing)} != {{'embed.weight'}}; "
                f"unexpected={sorted(unexpected)[:10]}"
            )
        if unexpected:
            raise RuntimeError(f"unexpected checkpoint keys: {sorted(unexpected)[:10]}")
        info["checkpoint_keys"] = len(clean)
        info["checkpoint_missing"] = sorted(missing)
        info["checkpoint_unexpected"] = sorted(unexpected)
        # the task-query table is not used by the streaming encoder; drop it
        if hasattr(sv.model, "embed"):
            del sv.model.embed
    sv.eval()
    if verbose:
        print(json.dumps(info, ensure_ascii=False), file=sys.stderr)
    return sv, info


def load_tokenizer(model_dir: str):
    import json as _json

    import sentencepiece as spm

    sp = spm.SentencePieceProcessor()
    sp.load(os.path.join(model_dir, "chn_jpn_yue_eng_ko_spectok.bpe.model"))
    with open(os.path.join(model_dir, "tokens.json"), "r", encoding="utf-8") as fh:
        token_list = _json.load(fh)
    return sp, token_list


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# streaming inference
# ---------------------------------------------------------------------------
def infer_stream(
    audio_path: str,
    block_ms: int = 660,
    ckpt: str | None = None,
    tier_switch: str | None = None,
    model_dir: str = DEFAULT_MODEL_DIR,
    device: str | None = None,
    verbose: bool = True,
) -> dict:
    tier_plan = parse_tier_switch(tier_switch)
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    t_load0 = time.perf_counter()
    sv, model_info = load_model(model_dir, device, ckpt, verbose=verbose)
    sp, token_list = load_tokenizer(model_dir)
    t_load = time.perf_counter() - t_load0

    wav, sr = read_audio(audio_path)
    num_samples = int(wav.shape[0])
    audio_s = num_samples / float(sr)
    blocks = make_plan(num_samples, block_ms, tier_plan)
    max_tier_frames = max(b["tier_frames"] for b in blocks)

    extractor = Feat.StreamingFeatureExtractor(dither=0.0)
    fstate = extractor.new_state()
    state = sv.init_state(
        batch_size=1,
        tier_frames=blocks[0]["tier_frames"],
        max_tier_frames=max_tier_frames,
        device=device,
    )

    total_mel = Feat.num_frames_for_samples(num_samples)
    total_lfr = Feat.num_lfr_frames(total_mel)
    committed_before = 0

    prev_frame_id = None  # CTC run-length state, carried across blocks
    global_frame = 0
    tokens: list[dict] = []
    per_block: list[dict] = []

    if verbose:
        print(
            f"[stream] {audio_path} sr={sr} samples={num_samples} "
            f"duration={audio_s:.3f}s blocks={len(blocks)} tier={tier_plan or block_ms} "
            f"device={device}",
            file=sys.stderr,
        )

    _sync(device)
    t_stream0 = time.perf_counter()
    for i, b in enumerate(blocks):
        is_final = i == len(blocks) - 1
        # expected number of *new* frames under the shared frame convention
        if is_final:
            expected_total = total_lfr
        else:
            expected_total = Feat.committed_lfr_frames(b["end_sample"])
        expected_n = expected_total - committed_before

        _sync(device)
        t0 = time.perf_counter()
        wav_block = wav[b["start_sample"] : b["end_sample"]]
        feats, n_valid, fstate = extractor.push(wav_block, is_final, fstate)
        _sync(device)
        t_feat = time.perf_counter() - t0

        if n_valid != expected_n:
            raise RuntimeError(
                f"block {i}: frontend produced {n_valid} frames, expected {expected_n} "
                f"(start={b['start_sample']} end={b['end_sample']} final={is_final})"
            )

        committed_ids: list[int] = []
        committed_pieces: list[str] = []
        t_fwd = 0.0
        if n_valid > 0:
            x = torch.from_numpy(np.ascontiguousarray(feats)).float().to(device)[None]
            _sync(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = sv.forward_online(
                    x, state, is_final=is_final, tier_frames=b["tier_frames"]
                )
            _sync(device)
            t_fwd = time.perf_counter() - t0
            frame_ids = out.ctc_logits[0].argmax(dim=-1).tolist()
            commit_ms = round(b["end_sample"] * 1000.0 / sr, 1)
            for j, tid in enumerate(frame_ids):
                if prev_frame_id is not None and tid == prev_frame_id:
                    continue  # collapse repeated frame predictions (across block edges too)
                prev_frame_id = tid
                if tid == BLANK_ID:
                    continue
                piece = token_list[tid] if 0 <= tid < len(token_list) else ""
                tok = dict(
                    token_id=int(tid),
                    piece=piece,
                    block_index=i,
                    frame_index=int(global_frame + j),
                    frame_end_ms=round((global_frame + j + 1) * 60.0, 1),
                    commit_ms=commit_ms,
                )
                tokens.append(tok)
                committed_ids.append(int(tid))
                committed_pieces.append(piece)
        else:
            commit_ms = round(b["end_sample"] * 1000.0 / sr, 1)
            # no new frames in this (necessarily final) block: just close the stream
            if is_final:
                state.finished = True
                state.clear_caches()

        per_block.append(
            dict(
                block_index=i,
                start_sample=int(b["start_sample"]),
                end_sample=int(b["end_sample"]),
                n_new_samples=int(b["n_new_samples"]),
                block_ms=int(b["block_ms"]),
                tier_frames=int(b["tier_frames"]),
                n_in_frames=int(n_valid),
                valid_len=int(n_valid),
                cum_feat_frames=int(committed_before + n_valid),
                commit_ms=commit_ms,
                ctc_committed=committed_ids,
                ctc_committed_pieces=committed_pieces,
                n_tokens_committed=len(committed_ids),
                feature_ms=round(t_feat * 1000.0, 3),
                forward_ms=round(t_fwd * 1000.0, 3),
            )
        )
        committed_before += n_valid
        global_frame += n_valid
        if verbose and (is_final or i == 0):
            print(
                f"[block {i}] samples=[{b['start_sample']},{b['end_sample']}) "
                f"frames={n_valid} tokens={len(committed_ids)} "
                f"feat={t_feat*1e3:.2f}ms fwd={t_fwd*1e3:.2f}ms",
                file=sys.stderr,
            )

    _sync(device)
    t_stream = time.perf_counter() - t_stream0
    if committed_before != total_lfr:
        raise RuntimeError(f"streamed {committed_before} frames, expected {total_lfr}")

    token_ids = [t["token_id"] for t in tokens]
    text = decode_ids(sp, token_ids)
    result = dict(
        audio=os.path.abspath(audio_path),
        recording_id=os.path.splitext(os.path.basename(audio_path))[0],
        sample_rate=int(sr),
        num_samples=num_samples,
        duration_s=round(audio_s, 4),
        block_ms=int(block_ms),
        tier_switch=tier_plan,
        model=model_info,
        dither=0.0,
        frame_unit_ms=60.0,
        n_blocks=len(blocks),
        total_feat_frames=int(total_lfr),
        total_valid_frames=int(committed_before),
        token_ids=token_ids,
        tokens=tokens,
        transcript=text,
        transcript_normalized=normalize_text(text),
        reference_transcript=None,
        per_block=per_block,
        timing=dict(
            device=device,
            load_s=round(t_load, 3),
            stream_s=round(t_stream, 4),
            audio_s=round(audio_s, 4),
            rtf=round(t_stream / audio_s, 4) if audio_s else None,
            rtf_with_load=round((t_load + t_stream) / audio_s, 4) if audio_s else None,
            block_total_ms_mean=round(
                sum(p["feature_ms"] + p["forward_ms"] for p in per_block)
                / max(1, len(per_block)),
                2,
            ),
            block_feature_ms_mean=round(
                sum(p["feature_ms"] for p in per_block) / max(1, len(per_block)), 2
            ),
            block_forward_ms_mean=round(
                sum(p["forward_ms"] for p in per_block) / max(1, len(per_block)), 2
            ),
            n_blocks=len(per_block),
        ),
    )
    if verbose:
        print(f"[done] tokens={len(tokens)} text={text!r}", file=sys.stderr)
        print(
            f"[timing] stream={t_stream:.3f}s audio={audio_s:.3f}s "
            f"RTF={result['timing']['rtf']} (with load {result['timing']['rtf_with_load']})",
            file=sys.stderr,
        )
    return result


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Per-block streaming inference (SenseVoice front-end)")
    ap.add_argument("--audio", required=True, help="wav/flac path (any sr, mono/stereo)")
    ap.add_argument("--block-ms", type=int, default=660, help="fixed block length in ms (60*k, 300..960)")
    ap.add_argument("--ckpt", default=None, help="fine-tuned checkpoint (C's {model: state_dict, ...})")
    ap.add_argument("--tier-switch", default=None,
                    help="cycle block lengths inside one sentence, e.g. 300,960,660")
    ap.add_argument("--out", default=None, help="write result JSON here (default: stdout)")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--device", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.block_ms % 60 or not (300 <= args.block_ms <= 960):
        raise SystemExit("--block-ms must be a multiple of 60 in [300, 960]")

    result = infer_stream(
        args.audio,
        block_ms=args.block_ms,
        ckpt=args.ckpt,
        tier_switch=args.tier_switch,
        model_dir=args.model_dir,
        device=args.device,
        verbose=not args.quiet,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        if not args.quiet:
            print(f"[out] {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
