"""Streaming WER for a block-causal model (D's own streaming forward).

Two uses:
  * pretrained weights, no fine-tuning  -> "streaming conversion loss" reference
  * a fine-tuned checkpoint (pass --model-pt) -> the deployed system

Usage:
  python run_stream_baseline.py --subset test-clean --block-ms 660 \
      --out out/stream660_test-clean.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

ROOT_DEFAULT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"
LS_DEFAULT = ("/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/"
              "LibriSpeech")


def build_manifest(ls_root: str, subset: str):
    items = []
    for trans in sorted(glob.glob(os.path.join(ls_root, subset, "*", "*", "*.trans.txt"))):
        chapter_dir = os.path.dirname(trans)
        with open(trans, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                key, text = line.split(" ", 1)
                items.append({"key": key, "ref": text,
                              "wav": os.path.join(chapter_dir, key + ".flac")})
    items.sort(key=lambda x: x["key"])
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--ls-root", default=LS_DEFAULT)
    ap.add_argument("--subset", default="test-clean")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--model-pt", default=None, help="override checkpoint file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-ms", type=int, default=660)
    ap.add_argument("--win-ms", type=int, default=0, help="attention window, default 2*C")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dither", type=float, default=0.0)
    ap.add_argument("--block-seq", default="", help="e.g. '300,960,660' for in-utterance switching")
    args = ap.parse_args()

    root = args.root
    model_dir = args.model_dir or os.path.join(root, "models", "SenseVoiceSmall")
    sys.path.insert(0, os.path.join(root, "eval", "src"))
    sys.path.insert(0, os.path.join(root, "eval"))

    import numpy as np
    import torch
    from model import SenseVoiceSmall
    from funasr.utils.load_utils import load_audio_text_image_video
    from lib import textnorm, wer
    from lib.stream import StreamingSenseVoice
    from lib.tokmap import token_pieces
    from lib.ctc_align import forced_align

    model, kwargs = SenseVoiceSmall.from_pretrained(model=model_dir, device=args.device,
                                                    disable_update=True)
    if args.model_pt:
        try:
            state = torch.load(args.model_pt, map_location=args.device, weights_only=False)
        except TypeError:
            state = torch.load(args.model_pt, map_location=args.device)
        for key in ("model", "state_dict", "model_state_dict"):
            if isinstance(state, dict) and key in state and isinstance(state[key], dict):
                state = state[key]
                break
        clean = {}
        for k, v in state.items():
            k = k[7:] if k.startswith("module.") else k
            # a wrapper may store the inner nn.Module under "model."
            if k.startswith("model.") and k[6:].startswith(("encoder.", "ctc.", "embed.")):
                k = k[6:]
            clean[k] = v
        missing, unexpected = model.load_state_dict(clean, strict=False)
        print(f"[init] loaded {args.model_pt}: missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("[init] missing keys:", missing[:8])
        if unexpected:
            print("[init] unexpected keys:", unexpected[:8])
    model.eval()
    frontend, tokenizer = kwargs["frontend"], kwargs["tokenizer"]
    frontend.dither = args.dither
    dev = args.device

    manifest = build_manifest(args.ls_root, args.subset)
    si, sn = (int(x) for x in args.shard.split("/"))
    manifest = [m for i, m in enumerate(manifest) if i % sn == si]
    if args.limit:
        manifest = manifest[: args.limit]
    print(f"[data] {len(manifest)} utterances from {args.subset}", flush=True)

    block_cfg = [int(x) for x in args.block_seq.split(",")] if args.block_seq else [args.block_ms]
    results = []
    t_start = time.time()
    for idx, it in enumerate(manifest):
        wav = load_audio_text_image_video([it["wav"]], fs=16000, audio_fs=16000,
                                          data_type="sound")[0].reshape(-1).float().cpu().numpy()
        c_ms = block_cfg[0]
        st = StreamingSenseVoice(model, frontend, tokenizer, device=dev,
                                 block_frames=c_ms // 60, win_frames=(args.win_ms or 2 * c_ms) // 60,
                                 dither=args.dither)
        hid_all, ctc_all, blocks = [], [], []
        pos = 0
        bi = 0
        while pos < len(wav):
            if args.block_seq:
                c_ms = block_cfg[bi % len(block_cfg)]
                if st.block_frames != c_ms // 60:
                    st.block_frames = c_ms // 60
                    st.win_frames = (2 * c_ms) // 60
            n = c_ms * 16
            chunk = wav[pos: pos + n]
            is_final = (pos + n) >= len(wav)
            t0 = time.perf_counter()
            out = st.push(chunk, c_ms, is_final=is_final)
            dt = time.perf_counter() - t0
            blocks.append({"bi": bi, "block_ms": c_ms, "valid_len": out["valid_len"],
                           "t_total_s": dt, "t_feat_s": out["t_feat_s"],
                           "t_enc_s": out["t_enc_s"],
                           "end_sample": min(pos + n, len(wav))})
            if out["valid_len"]:
                hid_all.append(out["hidden"][0].detach().cpu().numpy())
                ctc_all.append(out["ctc"][0].detach().cpu().numpy())
            pos += n
            bi += 1
        hid = np.concatenate(hid_all) if hid_all else np.zeros((0, 512), dtype=np.float32)
        ctc_np = np.concatenate(ctc_all) if ctc_all else np.zeros((0, 1), dtype=np.float32)
        yseq = torch.from_numpy(ctc_np).argmax(-1)
        yseq = torch.unique_consecutive(yseq, dim=-1)
        tok = yseq[yseq != model.blank_id].tolist()
        text = tokenizer.decode(tok)
        spans = forced_align(ctc_np, tok, blank=model.blank_id)
        cum = 0
        for b in blocks:
            cum += b["valid_len"]
            b["cum_frames_end"] = cum
        it.update({
            "hyp_raw": text,
            "hyp": " ".join(textnorm.normalize(text)),
            "tok_ids": tok,
            "tok_pieces": token_pieces(tokenizer, tok),
            "tok_spans": spans,
            "n_frames": int(hid.shape[0]),
            "n_samples": int(len(wav)),
            "blocks": blocks,
        })
        results.append(it)
        if (idx + 1) % 200 == 0:
            el = time.time() - t_start
            print(f"[run] {idx+1}/{len(manifest)} {el:.1f}s ({ (idx+1)/el:.2f} utt/s)", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        for it in results:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    pairs = [(" ".join(textnorm.normalize(it["ref"])).split(), it["hyp"].split()) for it in results]
    summary = wer.corpus_wer(pairs)
    enc_times = [b["t_enc_s"] for it in results for b in it["blocks"]]
    feat_times = [b["t_feat_s"] for it in results for b in it["blocks"]]
    audio_s = sum(it["n_samples"] for it in results) / 16000
    summary.update({
        "system": "stream_untrained" if not args.model_pt else "stream_finetuned",
        "subset": args.subset,
        "model_dir": model_dir,
        "model_pt": args.model_pt,
        "block_ms": args.block_ms,
        "block_seq": args.block_seq or None,
        "win_ms": args.win_ms or 2 * args.block_ms,
        "dither": args.dither,
        "n_utt": len(results),
        "audio_s": audio_s,
        "wall_s": round(time.time() - t_start, 2),
        "enc_s_per_block_median": float(np.median(enc_times)),
        "feat_s_per_block_median": float(np.median(feat_times)),
        "rtf_enc": float(sum(enc_times) / audio_s),
        "rtf_total": float((sum(enc_times) + sum(feat_times)) / audio_s),
    })
    summary_path = args.out.replace(".jsonl", ".summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("[done]", summary_path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
