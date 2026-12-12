"""Peak-memory / throughput probe for the chunked reference training forward."""
from __future__ import annotations

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streaming_sensevoice import load_streaming_sensevoice  # noqa: E402

MODEL_DIR = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/models/SenseVoiceSmall"
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def run_case(sv, B, T, tier=11, with_optim=True):
    blocks = [tier] * (T // tier) + ([T % tier] if T % tier else [])
    n = len(blocks)
    feats = torch.randn(B, T, 560, device=DEV)
    lens = torch.full((B,), T, dtype=torch.long, device=DEV)
    bl = torch.zeros(B, n, dtype=torch.long, device=DEV)
    bl[:] = torch.tensor(blocks, device=DEV)
    tf = torch.full((B,), tier, dtype=torch.long, device=DEV)
    targets = torch.randint(3, 200, (B, 20), device=DEV)
    tlens = torch.full((B,), 20, dtype=torch.long, device=DEV)
    opt = torch.optim.AdamW(sv.parameters(), lr=1e-5) if with_optim else None
    torch.cuda.reset_peak_memory_stats()
    sv.train()
    t0 = time.perf_counter()
    out = sv.forward_reference(feats, lens, bl, tf)
    loss = sv.ctc_loss(out.ctc_logits, out.out_lens, targets, tlens)
    if opt:
        opt.zero_grad(set_to_none=True)
    loss.backward()
    if opt:
        opt.step()
    if DEV.startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if DEV.startswith("cuda") else 0.0
    result = dict(
        B=B,
        T=T,
        blocks=n,
        audio_seconds=round(T * 0.06, 2),
        step_seconds=round(dt, 3),
        peak_allocated_GB=round(peak, 2),
        loss=float(loss.detach()),
    )
    del feats, loss, out
    torch.cuda.empty_cache()
    return result


def main() -> int:
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    sv = load_streaming_sensevoice(MODEL_DIR, device=DEV, verbose=False)
    results = []
    for B, T in [(1, 100), (2, 167), (4, 100)]:
        try:
            r = run_case(sv, B, T)
        except torch.cuda.OutOfMemoryError as exc:
            r = dict(B=B, T=T, error="OOM " + str(exc)[:80])
            torch.cuda.empty_cache()
        print(json.dumps(r))
        results.append(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
