"""Waveform-level future-leakage test (model + deterministic frontend).

Replace block k+1's *raw audio samples* with noise, recompute the offline
features (dither=0), and check that:
  * features of the already-committed frames (blocks 0..k) are bit-identical;
  * the reference forward's hidden states / CTC logits for blocks 0..k are
    bit-identical;
  * the modified frames really did change (sanity that the test bites).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streaming_sensevoice import load_streaming_sensevoice  # noqa: E402
from verify_streaming import load_features, setup_determinism  # noqa: E402

MODEL_DIR = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/models/SenseVoiceSmall"
AUDIO = (
    "/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/LibriSpeech/"
    "test-clean/1089/134686/1089-134686-0000.flac"
)
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def block_plan(n_samples: int, tier_ms: int, total_frames: int):
    step = tier_ms * 16
    blocks, s = [], 0
    while s < n_samples:
        e = min(s + step, n_samples)
        blocks.append((s, e))
        s = e
    cum = []
    prev = 0
    for i, (s, e) in enumerate(blocks):
        c = int((e - 880) // 960) + 1 if e >= 880 else 0
        cum.append(c)
    cum[-1] = total_frames
    lens, prev = [], 0
    for c in cum:
        lens.append(c - prev)
        prev = c
    return blocks, lens, cum


def main() -> int:
    setup_determinism()
    tier_ms = 660
    sv = load_streaming_sensevoice(MODEL_DIR, device=DEV, verbose=False)
    sv.eval()
    wav, sr = sf.read(AUDIO, dtype="float32")
    assert sr == 16000 and wav.ndim == 1
    feats0, T = load_features(AUDIO, MODEL_DIR)
    blocks, lens, cum = block_plan(len(wav), tier_ms, T)
    k = max(0, len(blocks) // 2 - 1)
    s, e = blocks[k + 1]
    cum_k = cum[k]
    rng = np.random.default_rng(0)
    wav2 = wav.copy()
    scale = float(np.std(wav[:s])) if s > 0 else 0.1
    wav2[s:e] = (rng.standard_normal(e - s) * scale).astype(np.float32)
    tmp = "/tmp/b_waveform_leak_mod.wav"
    sf.write(tmp, wav2, sr, subtype="FLOAT")
    feats2, T2 = load_features(tmp, MODEL_DIR)
    assert T2 == T, (T, T2)

    feat_prefix_equal = bool(torch.equal(feats0[:, :cum_k], feats2[:, :cum_k]))
    feat_changed = float((feats0[:, cum_k:] - feats2[:, cum_k:]).abs().max())

    def forward(feats):
        with torch.no_grad():
            return sv.forward_reference(
                feats.to(DEV),
                torch.tensor([T], device=DEV),
                torch.tensor([lens], device=DEV),
                torch.tensor([tier_ms // 60], device=DEV),
            )

    out0 = forward(feats0)
    out2 = forward(feats2)
    hidden_equal = bool(torch.equal(out0.hidden[:, :cum_k], out2.hidden[:, :cum_k]))
    ctc_equal = bool(torch.equal(out0.ctc_logits[:, :cum_k], out2.ctc_logits[:, :cum_k]))
    hidden_diff_after = float((out0.hidden[:, cum_k:] - out2.hidden[:, cum_k:]).abs().max())
    result = dict(
        audio=AUDIO,
        tier_ms=tier_ms,
        total_frames=T,
        blocks=len(blocks),
        k=k,
        replaced_block=k + 1,
        replaced_samples=[int(s), int(e)],
        cum_frames_prefix=int(cum_k),
        feature_prefix_bitwise_equal=feat_prefix_equal,
        feature_maxdiff_after=feat_changed,
        hidden_prefix_bitwise_equal=hidden_equal,
        ctc_prefix_bitwise_equal=ctc_equal,
        hidden_maxdiff_after=hidden_diff_after,
        sig=(
            "PASS"
            if feat_prefix_equal and hidden_equal and ctc_equal and feat_changed > 0 and hidden_diff_after > 0
            else "FAIL"
        ),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
