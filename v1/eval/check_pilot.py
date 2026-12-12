"""Independent re-evaluation of a C checkpoint (D's own eval chain).

1. checkpoint audit: tensor count, parameter count, task-embedding presence,
   CTC head shape, load_state_dict result;
2. dev subsets using C's *exact* val selection
   (train/sv_stream_lib.load_items + random.Random(cfg.seed).sample(n));
3. optional test-clean random sample with D's own seed;
4. WER with D's streaming reference forward, D's CTC greedy decode and D's text
   normalisation - no call into C's forward/decode/scoring.

Usage:
  python check_pilot.py --ckpt .../best.pt --out out/check.json \
      --dev-subsets dev-clean,dev-other --block-ms-list 300,660,960 \
      --dev-utts 400 --test-utts 0
  python check_pilot.py --out out/zero.json --dev-subsets dev-clean --block-ms 660
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time

ROOT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"
LS = "/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/LibriSpeech"
JSON_DIR = "/hpc_stor03/sjtu_home/xiangrui.wang/librispeech-word-timestamps-v1/json"
DEV = "cuda:0"


def build_manifest(subset):
    items = []
    for trans in sorted(glob.glob(os.path.join(LS, subset, "*", "*", "*.trans.txt"))):
        d = os.path.dirname(trans)
        for line in open(trans, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            key, text = line.split(" ", 1)
            items.append({"key": key, "ref": text, "wav": os.path.join(d, key + ".flac")})
    items.sort(key=lambda x: x["key"])
    return items


def c_dev_selection(subset, n, seed):
    """Reproduce C's validation subset: rng=random.Random(seed); rng.sample(items, n)."""
    sys.path.insert(0, os.path.join(ROOT, "train"))
    sys.path.insert(0, os.path.join(ROOT, "data"))
    import sv_stream_lib as L
    items = L.load_items(subset, JSON_DIR, "svstream")
    if n and len(items) > n:
        items = random.Random(seed).sample(items, n)
    out = []
    for it in items:
        out.append({"key": it.get("utt_id") or it.get("utterance_id"),
                    "ref": it.get("transcript"),
                    "wav": it.get("audio")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="omit to evaluate the pretrained base model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-ms", type=int, default=660)
    ap.add_argument("--block-ms-list", default="", help="e.g. 300,660,960 (overrides --block-ms)")
    ap.add_argument("--dev-subsets", default="dev-clean",
                    help="comma separated; C's val rule is applied per subset")
    ap.add_argument("--dev-utts", type=int, default=400)
    ap.add_argument("--test-utts", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--device", default=DEV)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(ROOT, "eval", "src"))
    sys.path.insert(0, os.path.join(ROOT, "eval"))
    import numpy as np
    import torch
    from model import SenseVoiceSmall
    from funasr.utils.load_utils import load_audio_text_image_video, extract_fbank
    from lib import textnorm, wer
    from lib.ref_full import forward_full_causal

    tiers = [int(x) for x in args.block_ms_list.split(",")] if args.block_ms_list \
        else [args.block_ms]
    report = {"checkpoint": args.ckpt, "block_ms_list": tiers,
              "dev_utts": args.dev_utts, "test_utts": args.test_utts}

    # ---------------------------------------------------------- checkpoint audit
    state = None
    if args.ckpt:
        try:
            state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(args.ckpt, map_location="cpu")
    top_keys = list(state.keys()) if isinstance(state, dict) else []
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break
    clean = None
    if state is not None:
        clean = {}
        for k, v in state.items():
            k = k[7:] if k.startswith("module.") else k
            if k.startswith("model.") and k[6:].startswith(("encoder.", "ctc.", "embed.")):
                k = k[6:]
            clean[k] = v
    audit = {
        "top_level_keys": [k for k in top_keys if k in ("model", "optimizer", "step", "epoch")],
        "n_tensors": len(clean) if clean is not None else None,
        "n_params": int(sum(v.numel() for v in clean.values() if hasattr(v, "numel")))
        if clean is not None else None,
        "has_task_embedding": any(k == "embed.weight" for k in clean) if clean else None,
        "ctc_head_shape": list(clean["ctc.ctc_lo.weight"].shape)
        if clean and "ctc.ctc_lo.weight" in clean else None,
        "ctc_bias_shape": list(clean["ctc.ctc_lo.bias"].shape)
        if clean and "ctc.ctc_lo.bias" in clean else None,
    }
    print("[audit]", json.dumps(audit), flush=True)

    model, kwargs = SenseVoiceSmall.from_pretrained(
        model=os.path.join(ROOT, "models", "SenseVoiceSmall"), device=args.device,
        disable_update=True)
    if clean is not None:
        missing, unexpected = model.load_state_dict(clean, strict=False)
    else:
        missing, unexpected = [], []
    audit["load_missing"] = list(missing)
    audit["load_unexpected"] = list(unexpected)
    audit["model_ctc_head_shape"] = list(model.ctc.ctc_lo.weight.shape)
    audit["model_n_params"] = int(sum(p.numel() for p in model.parameters()))
    print("[load] missing:", list(missing)[:5], "unexpected:", list(unexpected)[:5], flush=True)
    model.eval()
    frontend, tokenizer = kwargs["frontend"], kwargs["tokenizer"]
    frontend.dither = 0.0
    report["audit"] = audit

    def eval_items(items, tag, tier_ms):
        c_frames = tier_ms // 60
        win = 2 * c_frames
        t0 = time.time()
        rows = []
        for i, it in enumerate(items):
            wav = load_audio_text_image_video([it["wav"]], fs=16000, audio_fs=16000,
                                              data_type="sound")[0].reshape(-1).float().cpu().numpy()
            x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
            with torch.no_grad():
                feat, flen = extract_fbank([x], data_type="sound", frontend=frontend)
                feats = feat[0, : int(flen.reshape(-1)[0])].float().cpu().numpy()
                hid = forward_full_causal(model.encoder, feats, c_frames, win,
                                          device=args.device, pos_offset=4)
                lp = model.ctc.log_softmax(hid)
            y = lp[0].argmax(-1)
            y = torch.unique_consecutive(y, dim=-1)
            tok = y[y != model.blank_id].tolist()
            text = tokenizer.decode(tok)
            rows.append({"key": it["key"], "ref": it["ref"],
                         "hyp": " ".join(textnorm.normalize(text)), "hyp_raw": text})
            if (i + 1) % 100 == 0:
                print(f"[{tag}] {i+1}/{len(items)}", flush=True)
        pairs = [(" ".join(textnorm.normalize(r["ref"])).split(), r["hyp"].split())
                 for r in rows]
        st = wer.corpus_wer(pairs)
        st.pop("ops", None)
        st["wall_s"] = round(time.time() - t0, 1)
        st["block_ms"] = tier_ms
        print(f"[{tag}] WER {st['wer']*100:.3f}%  errors={st['errors']}/{st['ref_len']}",
              flush=True)
        with open(args.out.replace(".json", f"_{tag}.jsonl"), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return st

    # ---------------------------------------------- dev subsets at every tier
    dev_subsets = [s for s in args.dev_subsets.split(",") if s]
    for tier_ms in tiers:
        for sub in dev_subsets:
            items = c_dev_selection(sub, args.dev_utts, args.seed)
            key = f"{sub}_{tier_ms}"
            report[key] = eval_items(items, key, tier_ms)
            report[key]["selection"] = (
                f"train/sv_stream_lib.load_items('{sub}', source=svstream) + "
                f"random.Random({args.seed}).sample({args.dev_utts})  [C's val rule]")

    # ---------------------------------------------- optional test-clean sample
    if args.test_utts:
        tc = build_manifest("test-clean")
        sel = random.Random(args.seed).sample(tc, min(args.test_utts, len(tc)))
        sel.sort(key=lambda x: x["key"])
        for tier_ms in tiers:
            key = f"test-clean_{tier_ms}"
            report[key] = eval_items(sel, key, tier_ms)
            report[key]["selection"] = (
                f"test-clean trans.txt manifest, random.Random({args.seed}).sample({args.test_utts})")

    report["dither"] = 0.0
    report["pos_offset"] = 4
    report["decoding"] = "CTC greedy, acoustic frames only"
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("[done]", args.out)


if __name__ == "__main__":
    main()
