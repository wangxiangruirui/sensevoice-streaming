"""Offline SenseVoice baseline on LibriSpeech test subsets -> per-utterance JSONL.

The acoustic path mirrors model.SenseVoiceSmall.inference() exactly, except that
CTC decoding starts after the 4 rich-text query frames (encoder_out[:, 4:, :]),
which is exactly the span the pretrained CTC head was trained on
(see model.SenseVoiceSmall.forward: ctc loss uses encoder_out[:, 4:, :]).

Usage (inside the GPU container):
  python eval/run_offline_baseline.py --subset test-clean --out out/offline_test-clean.jsonl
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
                items.append({"key": key, "ref": text, "wav": os.path.join(chapter_dir, key + ".flac")})
    items.sort(key=lambda x: x["key"])
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--ls-root", default=LS_DEFAULT)
    ap.add_argument("--subset", default="test-clean")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n sharding over the manifest")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--language", default="en")
    ap.add_argument("--textnorm", default="woitn")
    ap.add_argument("--decode-from", type=int, default=4,
                    help="first encoder frame used for CTC decoding")
    ap.add_argument("--dither", type=float, default=0.0,
                    help="frontend dither; the stock WavFrontend default 1.0 makes "
                         "features non-reproducible across runs")
    ap.add_argument("--no-feat-cache", action="store_true")
    args = ap.parse_args()

    root = args.root
    model_dir = args.model_dir or os.path.join(root, "models", "SenseVoiceSmall")
    sys.path.insert(0, os.path.join(root, "eval", "src"))
    sys.path.insert(0, os.path.join(root, "eval"))

    import torch
    from model import SenseVoiceSmall
    from funasr.utils.load_utils import load_audio_text_image_video, extract_fbank
    from lib import textnorm, wer

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    t0 = time.time()
    model, kwargs = SenseVoiceSmall.from_pretrained(model=model_dir, device=args.device,
                                                    disable_update=True)
    model.eval()
    frontend = kwargs["frontend"]
    tokenizer = kwargs["tokenizer"]
    frontend.dither = args.dither
    dev = args.device
    load_s = time.time() - t0
    print(f"[init] model loaded in {load_s:.2f}s", flush=True)

    manifest = build_manifest(args.ls_root, args.subset)
    si, sn = (int(x) for x in args.shard.split("/"))
    manifest = [m for i, m in enumerate(manifest) if i % sn == si]
    if args.limit:
        manifest = manifest[: args.limit]
    print(f"[data] {len(manifest)} utterances from {args.subset} shard {args.shard}", flush=True)

    emb = model.embed
    blank_id = model.blank_id
    results = []
    n_done = 0
    t_start = time.time()
    for bs in range(0, len(manifest), args.batch_size):
        batch = manifest[bs: bs + args.batch_size]
        feats, flens, t_feat = [], [], 0.0
        for it in batch:
            t1 = time.time()
            audios = load_audio_text_image_video([it["wav"]], fs=frontend.fs,
                                                 audio_fs=16000, data_type="sound")
            feat, flen = extract_fbank(audios, data_type="sound", frontend=frontend)
            t_feat += time.time() - t1
            feats.append(feat[0])
            flens.append(int(flen[0]))
            it["n_feat_frames"] = int(flen[0])

        from torch.nn.utils.rnn import pad_sequence
        x = pad_sequence(feats, batch_first=True, padding_value=0.0).to(dev)
        lens = torch.tensor(flens, dtype=torch.long, device=dev)

        with torch.no_grad():
            q_lang = emb(torch.LongTensor([[model.lid_dict[args.language]]]).to(dev)).repeat(x.size(0), 1, 1)
            q_tn = emb(torch.LongTensor([[model.textnorm_dict[args.textnorm]]]).to(dev)).repeat(x.size(0), 1, 1)
            q_ee = emb(torch.LongTensor([[1, 2]]).to(dev)).repeat(x.size(0), 1, 1)
            inp = torch.cat([q_lang, q_ee, q_tn, x], dim=1)
            ilens = lens + 4
            torch.cuda.synchronize()
            t2 = time.time()
            enc, enc_lens = model.encoder(inp, ilens)
            torch.cuda.synchronize()
            t_enc = time.time() - t2
            logits = model.ctc.log_softmax(enc)

        for i, it in enumerate(batch):
            T = int(enc_lens[i].item())
            yseq = logits[i, args.decode_from:T].argmax(dim=-1)
            yseq = torch.unique_consecutive(yseq, dim=-1)
            tok = yseq[yseq != blank_id].tolist()
            text = tokenizer.decode(tok)
            it.update({
                "hyp_raw": text,
                "hyp": " ".join(textnorm.normalize(text)),
                "tok_ids": tok,
                "n_enc_frames": T,
                "t_feat_s": round(t_feat / len(batch), 4),
                "t_enc_s": round(t_enc, 4),
            })
            results.append(it)
        n_done += len(batch)
        if n_done % (args.batch_size * 20) == 0 or n_done == len(manifest):
            el = time.time() - t_start
            print(f"[run] {n_done}/{len(manifest)} utts, {el:.1f}s "
                  f"({n_done / max(el, 1e-9):.2f} utt/s)", flush=True)

    with open(args.out, "w", encoding="utf-8") as fh:
        for it in results:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    pairs = [(" ".join(textnorm.normalize(it["ref"])).split(), it["hyp"].split()) for it in results]
    summary = wer.corpus_wer(pairs)
    summary.update({
        "system": "offline_pretrained",
        "subset": args.subset,
        "model_dir": model_dir,
        "decode_from": args.decode_from,
        "language": args.language,
        "textnorm": args.textnorm,
        "batch_size": args.batch_size,
        "n_utt": len(results),
        "total_audio_s": sum(it["n_feat_frames"] * 0.06 for it in results),
        "wall_s": round(time.time() - t_start, 2),
        "load_s": round(load_s, 2),
    })
    summary_path = args.out.replace(".jsonl", ".summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("ops",)}, ensure_ascii=False,
                     indent=2), flush=True)
    print("[done]", summary_path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
