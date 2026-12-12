"""Sanity check: the original (unmodified, prefix + full attention) path still
decodes real English with the loaded checkpoint.  This proves the checkpoint /
CTC head / layer loading are correct; the streaming path is expected to be bad
before fine-tuning (causal mask + removed task prefixes)."""
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streaming_sensevoice import load_streaming_sensevoice  # noqa: E402
from verify_streaming import load_features, setup_determinism  # noqa: E402

MODEL_DIR = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/models/SenseVoiceSmall"
AUDIO = (
    "/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/LibriSpeech/"
    "dev-clean/2277/149897/2277-149897-0000.flac"
)
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def detok(tokens, ids):
    out = []
    for i in ids:
        t = tokens[i]
        if t.startswith("<") or t.startswith("["):
            continue
        if t.startswith("▁"):
            out.append(" " + t[1:])
        else:
            out.append(t)
    return "".join(out).strip()


def main() -> int:
    setup_determinism()
    sv = load_streaming_sensevoice(MODEL_DIR, device=DEV, keep_task_embedding=True, verbose=False)
    sv.eval()
    with open(os.path.join(MODEL_DIR, "tokens.json"), "r", encoding="utf-8") as fh:
        tokens = json.load(fh)
    feats, T = load_features(AUDIO, MODEL_DIR)
    feats = feats.to(DEV)
    ids = torch.tensor([0, 1, 2, 15], device=DEV)
    prefix = sv.model.embed(ids)[None]
    x = torch.cat([prefix, feats], dim=1)
    with torch.no_grad():
        h, _ = sv.model.encoder(x, torch.tensor([T + 4], device=DEV))
        logits = sv.model.ctc.ctc_lo(h)[0, 4 : T + 4]
        pred = logits.argmax(-1)
        pred = torch.unique_consecutive(pred, dim=-1)
        pred = pred[pred != 0].tolist()
        text = detok(tokens, pred)
        print("frames:", T)
        print("offline full-context decode (with 4 task prefixes):")
        print(text[:400])
    # streaming decode with the causal model for comparison
    sv2 = load_streaming_sensevoice(MODEL_DIR, device=DEV, keep_task_embedding=False, verbose=False)
    sv2.eval()
    blocks = [11] * (T // 11) + ([T % 11] if T % 11 else [])
    outs, hidden, logits = sv2.forward_online_blocks(feats[0], blocks, tier_frames=11)
    pred = logits[0].argmax(-1)
    pred = torch.unique_consecutive(pred, dim=-1)
    pred = pred[pred != 0].tolist()
    print("\nstreaming causal decode before fine-tuning (expected degenerate):")
    print(detok(tokens, pred)[:400])
    print("\nnonblank frames: offline", int((logits[0].argmax(-1) != 0).sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
