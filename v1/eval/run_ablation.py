"""Ablation: where does the streaming conversion loss come from?

Modes (full-sequence forwards, fast; no block-by-block loop):
  offline_noquery   bidirectional attention, 4 rich-text query frames removed
  causal_unbounded  per-frame causal attention, whole utterance = one block
  causal_blockconv  per-frame causal + 2C window from block start + FSMN zeros
                    at every block's right edge  == the training reference
                    semantics agreed in the public spec

Usage:
  python run_ablation.py --subset test-clean --limit 300 --block-ms 660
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
    ap.add_argument("--subset", default="test-clean")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--block-ms", type=int, default=660)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--modes", default="offline_noquery,causal_unbounded,causal_blockconv")
    args = ap.parse_args()

    root = args.root
    sys.path.insert(0, os.path.join(root, "eval", "src"))
    sys.path.insert(0, os.path.join(root, "eval"))

    import numpy as np
    import torch
    from model import SenseVoiceSmall
    from funasr.utils.load_utils import load_audio_text_image_video, extract_fbank
    from lib import textnorm, wer
    from lib.ref_full import forward_full_causal

    model, kwargs = SenseVoiceSmall.from_pretrained(
        model=os.path.join(root, "models", "SenseVoiceSmall"), device=args.device,
        disable_update=True)
    model.eval()
    frontend, tokenizer = kwargs["frontend"], kwargs["tokenizer"]
    frontend.dither = 0.0

    items = build_manifest(args.ls_root, args.subset)[: args.limit]
    modes = args.modes.split(",")
    c_frames = args.block_ms // 60
    results = {m: [] for m in modes}
    print(f"[data] {len(items)} utts, modes={modes}, block={args.block_ms}ms", flush=True)

    for idx, it in enumerate(items):
        wav = load_audio_text_image_video([it["wav"]], fs=16000, audio_fs=16000,
                                          data_type="sound")[0].reshape(-1).float().cpu().numpy()
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        with torch.no_grad():
            feat, flen = extract_fbank([x], data_type="sound", frontend=frontend)
        feats = feat[0, : int(flen.reshape(-1)[0])].float().cpu().numpy()
        t = feats.shape[0]
        for mode in modes:
            with torch.no_grad():
                if mode == "offline_noquery":
                    xx = torch.from_numpy(feats).float().to(args.device)[None] * (512 ** 0.5)
                    pos = torch.arange(1, t + 1, device=args.device)[None, :]
                    xx = xx + model.encoder.embed.encode(pos, xx.shape[-1], torch.float32)
                    hid, _ = model.encoder(xx, torch.tensor([t]).to(args.device))
                elif mode == "causal_unbounded":
                    hid = forward_full_causal(model.encoder, feats, t, 10 ** 6,
                                              device=args.device)
                elif mode == "causal_blockconv":
                    hid = forward_full_causal(model.encoder, feats, c_frames, 2 * c_frames,
                                              device=args.device)
                else:
                    raise SystemExit(f"unknown mode {mode}")
                lp = model.ctc.log_softmax(hid)
            y = lp[0].argmax(-1)
            y = torch.unique_consecutive(y, dim=-1)
            tok = y[y != model.blank_id].tolist()
            hyp = " ".join(textnorm.normalize(tokenizer.decode(tok)))
            results[mode].append((it["key"], it["ref"], hyp))
        if (idx + 1) % 50 == 0:
            print(f"[run] {idx+1}/{len(items)}", flush=True)

    out = {}
    for mode in modes:
        pairs = [(" ".join(textnorm.normalize(r)).split(), h.split())
                 for _, r, h in results[mode]]
        st = wer.corpus_wer(pairs)
        out[mode] = {k: st[k] for k in ("n_utt", "ref_len", "errors", "wer",
                                        "sub_rate", "ins_rate", "del_rate")}
        print(mode, json.dumps(out[mode]), flush=True)
    out["_config"] = {"subset": args.subset, "limit": args.limit,
                      "block_ms": args.block_ms, "dither": 0.0,
                      "pos_offset": 4, "decode_from": "acoustic frames only"}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"summary": out, "results": results}, fh, ensure_ascii=False, indent=1)
    print("[done]", args.out)


if __name__ == "__main__":
    main()
