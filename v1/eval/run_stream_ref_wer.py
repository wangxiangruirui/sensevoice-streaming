"""Streaming-semantics WER, fast path: one full-sequence forward per utterance
with the training-reference masks (per-frame causal, 2C window from the block
start, FSMN zeros past every block's right edge).

This is the same semantics as the deployed block-cached forward; D verified the
two agree to max|dH| ~1.5e-4 with 100% CTC argmax agreement (test_stream_equiv),
so WER is measured here and *timing* is measured with the real incremental path
in run_stream_timing.py.

Usage:
  python run_stream_ref_wer.py --block-ms 660 --subsets test-clean,test-other
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT_DEFAULT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"
LS_DEFAULT = ("/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/"
              "LibriSpeech")


def build_manifest(ls_root, subset):
    items = []
    for trans in sorted(glob.glob(os.path.join(ls_root, subset, "*", "*", "*.trans.txt"))):
        d = os.path.dirname(trans)
        for line in open(trans, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            key, text = line.split(" ", 1)
            items.append({"key": key, "ref": text, "wav": os.path.join(d, key + ".flac")})
    items.sort(key=lambda x: x["key"])
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--ls-root", default=LS_DEFAULT)
    ap.add_argument("--subsets", default="test-clean,test-other")
    ap.add_argument("--block-ms", type=int, default=660)
    ap.add_argument("--win-ms", type=int, default=0)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--model-pt", default=None)
    ap.add_argument("--pos-offset", type=int, default=4)
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    root = args.root
    model_dir = args.model_dir or os.path.join(root, "models", "SenseVoiceSmall")
    sys.path.insert(0, os.path.join(root, "eval", "src"))
    sys.path.insert(0, os.path.join(root, "eval"))

    import numpy as np
    import torch
    from model import SenseVoiceSmall
    from funasr.utils.load_utils import load_audio_text_image_video, extract_fbank
    from lib import textnorm, wer
    from lib.ref_full import forward_full_causal
    from lib.tokmap import token_pieces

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
            if k.startswith("model.") and k[6:].startswith(("encoder.", "ctc.", "embed.")):
                k = k[6:]
            clean[k] = v
        missing, unexpected = model.load_state_dict(clean, strict=False)
        print(f"[init] {args.model_pt}: missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()
    frontend, tokenizer = kwargs["frontend"], kwargs["tokenizer"]
    frontend.dither = 0.0
    c_frames = args.block_ms // 60
    win = (args.win_ms or 2 * args.block_ms) // 60
    prefix = args.out_prefix or os.path.join(root, "eval", "out", f"ref{args.block_ms}")

    for subset in args.subsets.split(","):
        items = build_manifest(args.ls_root, subset)
        if args.limit:
            items = items[: args.limit]
        print(f"[data] {subset}: {len(items)} utts", flush=True)
        rows = []
        t0 = __import__("time").time()
        for i, it in enumerate(items):
            wav = load_audio_text_image_video([it["wav"]], fs=16000, audio_fs=16000,
                                              data_type="sound")[0].reshape(-1).float().cpu().numpy()
            x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
            with torch.no_grad():
                feat, flen = extract_fbank([x], data_type="sound", frontend=frontend)
                feats = feat[0, : int(flen.reshape(-1)[0])].float().cpu().numpy()
                hid = forward_full_causal(model.encoder, feats, c_frames, win,
                                          device=args.device, pos_offset=args.pos_offset)
                lp = model.ctc.log_softmax(hid)
            y = lp[0].argmax(-1)
            y = torch.unique_consecutive(y, dim=-1)
            tok = y[y != model.blank_id].tolist()
            text = tokenizer.decode(tok)
            rows.append({"key": it["key"], "ref": it["ref"],
                         "hyp": " ".join(textnorm.normalize(text)),
                         "hyp_raw": text, "tok_ids": tok,
                         "tok_pieces": token_pieces(tokenizer, tok),
                         "n_samples": int(len(wav)), "n_frames": int(feats.shape[0])})
            if (i + 1) % 500 == 0:
                el = __import__("time").time() - t0
                print(f"[run] {i+1}/{len(items)} {el:.1f}s ({(i+1)/el:.2f} utt/s)", flush=True)
        pairs = [(" ".join(textnorm.normalize(r["ref"])).split(), r["hyp"].split())
                 for r in rows]
        st = wer.corpus_wer(pairs)
        out = f"{prefix}_{subset}.jsonl"
        with open(out, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary = dict(st)
        summary.update({"system": "stream_ref" if not args.model_pt else "stream_finetuned_ref",
                        "subset": subset, "block_ms": args.block_ms, "win_ms": win * 60,
                        "pos_offset": args.pos_offset, "model_pt": args.model_pt,
                        "n_utt": len(rows)})
        summary.pop("ops", None)
        with open(f"{prefix}_{subset}.summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        print(f"[{subset}] WER {st['wer']*100:.3f}%  errors={st['errors']}/{st['ref_len']}",
              flush=True)
    print("[done]")


if __name__ == "__main__":
    main()
