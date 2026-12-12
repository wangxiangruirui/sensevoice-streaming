"""Training smoke test: one-step-per-iteration fine-tuning through the
chunked reference forward, plus checkpoint save/load round trip.

This is the minimal integration C needs: model -> forward_reference -> ctc_loss
-> backward -> optimizer step -> save_state_dict -> load_state_dict.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streaming_sensevoice import load_streaming_sensevoice  # noqa: E402

MODEL_DIR = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/models/SenseVoiceSmall"
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def main() -> int:
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sv = load_streaming_sensevoice(MODEL_DIR, device=DEV, verbose=False)
    sv.train()

    B, T, tier = 2, 40, 5
    feats = torch.randn(B, T, 560, device=DEV)
    lens = torch.tensor([40, 30], device=DEV)
    blocks = [5] * 8
    bl = torch.zeros(B, 8, dtype=torch.long, device=DEV)
    bl[0] = torch.tensor(blocks)
    bl[1, :6] = torch.tensor(blocks[:6])
    tf = torch.tensor([tier, tier], device=DEV)
    targets = torch.randint(3, 200, (B, 12), device=DEV)
    tlens = torch.tensor([12, 9], device=DEV)

    opt = torch.optim.AdamW(sv.parameters(), lr=1e-5)
    before = {n: p.detach().clone() for n, p in sv.named_parameters() if n != "embed.weight"}

    losses, grad_norms = [], []
    for step in range(3):
        out = sv.forward_reference(feats, lens, bl, tf)
        loss = sv.ctc_loss(out.ctc_logits, out.out_lens, targets, tlens)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(list(sv.parameters()), 5.0)
        opt.step()
        losses.append(float(loss.detach()))
        grad_norms.append(float(gn))
        print(f"step {step}: loss={losses[-1]:.4f} grad_norm={grad_norms[-1]:.3f}")

    changed = 0
    for n, p in sv.named_parameters():
        if n == "embed.weight":
            continue
        if not torch.equal(before[n], p.detach()):
            changed += 1

    # save / load round trip
    sd = sv.state_dict()
    path = os.path.join(tempfile.gettempdir(), "streaming_sensevoice_roundtrip.pt")
    torch.save(sd, path)
    n_keys = len(sd)
    sd2 = torch.load(path, map_location="cpu", weights_only=True)
    sv2 = load_streaming_sensevoice(MODEL_DIR, device=DEV, verbose=False)
    res = sv2.load_state_dict(sd2, strict=True)
    sv.eval()
    sv2.eval()
    with torch.no_grad():
        a = sv.forward_reference(feats, lens, bl, tf, with_ctc=False).hidden
        b = sv2.forward_reference(feats, lens, bl, tf, with_ctc=False).hidden
    roundtrip_max = float((a - b).abs().max())

    result = dict(
        losses=losses,
        grad_norms=grad_norms,
        params_changed=changed,
        saved_keys=n_keys,
        load_result=[list(res.missing_keys), list(res.unexpected_keys)],
        roundtrip_maxdiff=roundtrip_max,
        optimizer="AdamW lr=1e-5, clip 5.0",
        all_finite=all(map(lambda x: x == x, losses)),
        sig=(
            "PASS"
            if (all(x == x for x in losses) and changed > 100 and roundtrip_max == 0.0)
            else "FAIL"
        ),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
