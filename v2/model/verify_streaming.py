"""Verification for the streaming SenseVoice front-end (Agent B).

Checks, on one recording (or random features):
  1. layer fidelity  : our full-context reference == unmodified pretrained
                       encoder (with the four task-query frames prepended).
  2. equivalence     : chunked training reference == online cached forward,
                       per block: hidden states, CTC logits, valid lengths.
  3. leakage         : replacing block k+1 features leaves blocks 1..k
                       bit-identical (reference forward), and online outputs
                       already returned never change.
  4. gradients       : CTC loss backprop reaches every retained parameter.
  5. timing          : reference forward and online per-block latency.

Usage inside the sensevoice image on the HPC debug node::

  python verify_streaming.py \
      --audio /hpc_stor03/.../LibriSpeech/dev-clean/2277/149897/2277-149897-0000.flac \
      --tier-ms 660 --out /hpc_stor03/.../model/verify_results.json

Random-feature smoke:  --random --frames 120
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streaming_sensevoice import SenseVoiceStream, load_streaming_sensevoice  # noqa: E402

DEFAULT_MODEL_DIR = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/models/SenseVoiceSmall"


# ---------------------------------------------------------------------------
def setup_determinism() -> None:
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_features(audio: str, model_dir: str) -> tuple[torch.Tensor, int]:
    """Deterministic WavFrontend features (dither=0) -> float32 [1, T, 560]."""
    import numpy as np
    import soundfile as sf
    from funasr.frontends.wav_frontend import WavFrontend

    with open(os.path.join(model_dir, "config.yaml"), "rb") as fh:
        cfg = yaml.load(fh, Loader=yaml.SafeLoader)
    fconf = dict(cfg["frontend_conf"])
    fconf.pop("cmvn_file", None)
    frontend = WavFrontend(
        cmvn_file=os.path.join(model_dir, "am.mvn"), dither=0.0, **fconf
    )
    wav_np, sr = sf.read(audio, dtype="float32", always_2d=False)
    if wav_np.ndim > 1:
        wav_np = wav_np.mean(axis=1)
    wav = torch.from_numpy(np.ascontiguousarray(wav_np))
    if sr != fconf.get("fs", 16000):
        import torchaudio.functional as AF

        wav = AF.resample(wav, sr, fconf["fs"])
    feats, lens = frontend(wav[None, :], torch.tensor([wav.shape[0]]))
    assert int(lens[0]) == int(feats.shape[1])
    return feats.float(), int(feats.shape[1])


def make_blocks(total: int, tier: int) -> list[int]:
    blocks = [tier] * (total // tier)
    if total % tier:
        blocks.append(total % tier)
    return blocks


def md(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a.double() - b.double()).abs()
    return dict(max=float(d.max()), mean=float(d.mean()), rel_mean=float(d.mean() / (b.double().abs().mean() + 1e-12)))


def argmax_seg(logits: torch.Tensor, start: int, end: int) -> list[int]:
    return logits[0, start:end].argmax(-1).tolist()


# ---------------------------------------------------------------------------
def check_fidelity(sv: SenseVoiceStream, feats: torch.Tensor, device: str) -> dict:
    """Full-context reference (with the 4 task queries prepended) vs original.

    With the four task-query frames in the input the first acoustic frame is at
    sequence index 4 and the original sinusoidal encoding gives it position 5
    (positions are 1..T+4).  Production streaming uses ``pos_offset=4`` so that
    the first *acoustic* frame also gets position 5; for this check we build a
    ``pos_offset=0`` view on the same weights, which reproduces the original
    unmodified indexing exactly.
    """
    sv0 = SenseVoiceStream(sv.model, pos_offset=0, info=sv.info)
    sv0.eval()
    T = feats.shape[1]
    ids = torch.tensor([0, 1, 2, 15], device=device)  # lang auto / event / event / textnorm woitn
    prefix = sv.model.embed(ids)[None]
    x_full = torch.cat([prefix, feats], dim=1)
    lens = torch.tensor([T + 4], device=device)
    with torch.no_grad():
        orig_h, orig_lens = sv.model.encoder(x_full.clone(), lens)  # forward scales in place!
        ref = sv0.forward_reference(
            x_full,
            lens,
            torch.tensor([[T + 4]], device=device),
            torch.tensor([T + 4], device=device),
            with_ctc=False,
            attention_mode="full",
            conv_mode="full",
        )
    out = md(ref.hidden, orig_h)
    out["out_lens_equal"] = bool(torch.equal(ref.out_lens, orig_lens.long()))
    out["position_check"] = "pos_offset=0 with 4 prefix frames == original positions 1..T+4"
    out["sig"] = "PASS" if out["max"] < 1e-5 else "FAIL"
    return out


def check_equivalence(
    sv: SenseVoiceStream,
    feats: torch.Tensor,
    blocks: list[int],
    tier: int,
    device: str,
    run_grad: bool = True,
) -> dict:
    T = int(sum(blocks))
    lens = torch.tensor([T], device=device)
    bl = torch.tensor([blocks], device=device)
    tf = torch.tensor([tier], device=device)
    with torch.no_grad():
        t0 = time.perf_counter()
        ref = sv.forward_reference(feats, lens, bl, tf)
        t_ref = time.perf_counter() - t0
        t0 = time.perf_counter()
        outs, hidden_on, logits_on = sv.forward_online_blocks(feats[0], blocks, tier)
        t_on = time.perf_counter() - t0
    hidden_d = md(hidden_on, ref.hidden)
    ctc_d = md(logits_on, ref.ctc_logits)
    am_ref = ref.ctc_logits.argmax(-1)
    am_on = logits_on.argmax(-1)
    frame_equal = (am_ref == am_on)
    per_block = []
    pos = 0
    for i, ln in enumerate(blocks):
        r = ref.hidden[0, pos : pos + ln]
        o = outs[i].hidden[0]
        cb_r = ref.ctc_logits[0, pos : pos + ln]
        cb_o = outs[i].ctc_logits[0]
        diff = (r.double() - o.double()).abs()
        absmax = float(r.double().abs().max())
        per_block.append(
            dict(
                block_index=i,
                n_in_frames=ln,
                valid_len=int(outs[i].out_lens[0]),
                hidden_shape=list(o.shape),
                ctc_shape=list(cb_o.shape),
                hidden_sum=float(r.double().sum()),
                hidden_sum_online=float(o.double().sum()),
                hidden_sum_rel_err=float(
                    (r.double().sum() - o.double().sum()).abs()
                    / (r.double().sum().abs() + 1e-12)
                ),
                hidden_absmax=absmax,
                hidden_maxdiff=float(diff.max()),
                hidden_maxdiff_rel=float(diff.max() / max(absmax, 1e-12)),
                ctc_maxdiff=float((cb_r.double() - cb_o.double()).abs().max()),
                ctc_argmax_head=argmax_seg(cb_r, 0, min(3, ln)),
                ctc_argmax_tail=argmax_seg(cb_r, max(0, ln - 3), ln),
                ctc_argmax_head_online=argmax_seg(cb_o, 0, min(3, ln)),
                ctc_argmax_tail_online=argmax_seg(cb_o, max(0, ln - 3), ln),
                ctc_argmax_equal=bool(
                    (cb_r.argmax(-1) == cb_o.argmax(-1)).all()
                ),
            )
        )
        pos += ln
    out = dict(
        n_blocks=len(blocks),
        total_frames=T,
        valid_len_sum=int(ref.out_lens.sum()),
        hidden=hidden_d,
        ctc=ctc_d,
        ctc_argmax_frame_equal=float(frame_equal.float().mean()),
        ctc_argmax_all_equal=bool(frame_equal.all()),
        reference_seconds=round(t_ref, 4),
        online_seconds=round(t_on, 4),
        per_block=per_block,
        hidden_sum_rel_err_max=max(b["hidden_sum_rel_err"] for b in per_block),
        hidden_maxdiff_rel_max=max(b["hidden_maxdiff_rel"] for b in per_block),
        criterion="hidden_sum rel err < 1e-4 and CTC argmax 100% (ALIGN_PROTOCOL)",
    )
    out["sig"] = (
        "PASS"
        if out["hidden_sum_rel_err_max"] < 1e-4 and out["ctc_argmax_all_equal"]
        else "FAIL"
    )
    return out


def check_leakage(
    sv: SenseVoiceStream,
    feats: torch.Tensor,
    blocks: list[int],
    tier: int,
    device: str,
    k: int | None = None,
) -> dict:
    T = int(sum(blocks))
    n = len(blocks)
    if k is None:
        k = max(0, n // 2 - 1)
    starts = [sum(blocks[: i + 1]) for i in range(n)]
    seg_start = starts[k]
    seg_end = starts[k + 1]
    lens = torch.tensor([T], device=device)
    bl = torch.tensor([blocks], device=device)
    tf = torch.tensor([tier], device=device)
    with torch.no_grad():
        base = sv.forward_reference(feats, lens, bl, tf)
        noise = torch.randn_like(feats[:, seg_start:seg_end])
        feats2 = feats.clone()
        feats2[:, seg_start:seg_end] = noise * feats[:, :seg_start].std().clamp_min(1e-3)
        mod = sv.forward_reference(feats2, lens, bl, tf)
    same_hidden = torch.equal(base.hidden[:, :seg_start], mod.hidden[:, :seg_start])
    same_ctc = torch.equal(base.ctc_logits[:, :seg_start], mod.ctc_logits[:, :seg_start])
    am_same = bool(
        (base.ctc_logits[:, :seg_start].argmax(-1) == mod.ctc_logits[:, :seg_start].argmax(-1)).all()
    )
    # Online path: outputs for blocks 0..k are produced before block k+1 is
    # even passed in, so they cannot depend on it.  Verify the already-returned
    # tensors are unchanged when the state is driven twice with the same first
    # k+1 blocks (the second run's later block is different, but never fed).
    with torch.no_grad():
        st = sv.init_state(1, tier_frames=tier, max_tier_frames=tier, device=device)
        committed = []
        pos = 0
        for i in range(k + 1):
            committed.append(sv.forward_online(feats[:, pos : pos + blocks[i]], st).hidden.clone())
            pos += blocks[i]
        st.clear_caches()
        st.n_frames = 0
        st.finished = False
        pos = 0
        again = []
        for i in range(k + 1):
            again.append(sv.forward_online(feats[:, pos : pos + blocks[i]], st).hidden.clone())
            pos += blocks[i]
    online_same = all(torch.equal(a, b) for a, b in zip(committed, again))
    return dict(
        k=k,
        replaced_block=k + 1,
        replaced_frames=[seg_start, seg_end],
        hidden_bitwise_equal=same_hidden,
        ctc_bitwise_equal=same_ctc,
        ctc_argmax_equal=am_same,
        maxdiff_before=float((base.hidden[:, :seg_start] - mod.hidden[:, :seg_start]).abs().max()),
        online_committed_stable=bool(online_same),
        sig="PASS" if (same_hidden and same_ctc and online_same) else "FAIL",
    )


def check_gradients(
    sv: SenseVoiceStream,
    feats: torch.Tensor,
    blocks: list[int],
    tier: int,
    device: str,
) -> dict:
    T = int(sum(blocks))
    lens = torch.tensor([T], device=device)
    bl = torch.tensor([blocks], device=device)
    tf = torch.tensor([tier], device=device)
    sv.train()
    fg = feats.detach().clone().requires_grad_(True)
    out = sv.forward_reference(fg, lens, bl, tf)
    targets = torch.randint(3, 200, (1, 12), device=device)
    tlens = torch.tensor([12], device=device)
    loss = sv.ctc_loss(out.ctc_logits, out.out_lens, targets, tlens)
    loss.backward()
    sv.eval()
    n_none, n_bad = 0, 0
    unused = []
    for name, p in sv.named_parameters():
        if name == "embed.weight":  # task-query embedding is intentionally unused
            unused.append(name)
            continue
        if p.grad is None:
            n_none += 1
        elif not torch.isfinite(p.grad).all():
            n_bad += 1
    out = dict(
        loss=float(loss),
        params_without_grad=n_none,
        params_nonfinite_grad=n_bad,
        unused_task_embedding=bool(unused),
        input_grad_finite=bool(torch.isfinite(fg.grad).all()),
        has_task_embedding=hasattr(sv.model, "embed"),
    )
    sv.zero_grad(set_to_none=True)
    out["sig"] = "PASS" if (n_none == 0 and n_bad == 0 and out["input_grad_finite"]) else "FAIL"
    return out


def check_tier_switch(
    sv: SenseVoiceStream,
    feats: torch.Tensor,
    blocks: list[int],
    tiers: list[int],
    max_tier: int,
    device: str,
) -> dict:
    """Sentence-internal tier switch: per-block C changes, cache keeps max tier."""
    T = int(sum(blocks))
    lens = torch.tensor([T], device=device)
    bl = torch.tensor([blocks], device=device)
    tpb = torch.tensor([tiers], device=device)
    tf = torch.tensor([max(tiers)], device=device)
    with torch.no_grad():
        ref = sv.forward_reference(feats[:, :T], lens, bl, tf, tier_per_block=tpb)
        st = sv.init_state(1, tier_frames=max(tiers), max_tier_frames=max_tier, device=device)
        per_block = []
        pos = 0
        hidden_parts = []
        logits_parts = []
        for i, (ln, c) in enumerate(zip(blocks, tiers)):
            o = sv.forward_online(
                feats[:, pos : pos + ln], st, is_final=(i == len(blocks) - 1), tier_frames=c
            )
            r = ref.hidden[0, pos : pos + ln]
            cb = o.hidden[0]
            diff = (r.double() - cb.double()).abs()
            scale = r.double().abs().max().clamp_min(1e-9)
            per_block.append(
                dict(
                    block_index=i,
                    n_in_frames=ln,
                    tier_frames=c,
                    hidden_absmax=float(r.double().abs().max()),
                    hidden_maxdiff=float(diff.max()),
                    hidden_maxdiff_rel=float(diff.max() / scale),
                    ctc_maxdiff=float(
                        (ref.ctc_logits[0, pos : pos + ln].double() - o.ctc_logits[0].double())
                        .abs()
                        .max()
                    ),
                )
            )
            pos += ln
            hidden_parts.append(o.hidden)
            logits_parts.append(o.ctc_logits)
    hidden_all = torch.cat(hidden_parts, dim=1)
    logits_all = torch.cat(logits_parts, dim=1)
    d_h = md(hidden_all, ref.hidden)
    d_c = md(logits_all, ref.ctc_logits)
    argmax_eq = bool((logits_all.argmax(-1) == ref.ctc_logits.argmax(-1)).all())
    out = dict(
        blocks=blocks,
        tiers=tiers,
        max_tier_frames=max_tier,
        hidden=d_h,
        ctc=d_c,
        ctc_argmax_all_equal=argmax_eq,
        per_block=per_block,
    )
    max_rel = max(b["hidden_maxdiff_rel"] for b in per_block) if per_block else 0.0
    out["hidden_maxdiff_rel_max"] = max_rel
    out["sig"] = "PASS" if (max_rel < 1e-4 and argmax_eq) else "FAIL"
    return out


def check_timing(
    sv: SenseVoiceStream, feats: torch.Tensor, blocks: list[int], tier: int, device: str
) -> dict:
    T = int(sum(blocks))
    lens = torch.tensor([T], device=device)
    bl = torch.tensor([blocks], device=device)
    tf = torch.tensor([tier], device=device)
    with torch.no_grad():
        for _ in range(2):
            sv.forward_reference(feats, lens, bl, tf)
        reps = 5
        t0 = time.perf_counter()
        for _ in range(reps):
            sv.forward_reference(feats, lens, bl, tf)
        ref_s = (time.perf_counter() - t0) / reps

        for _ in range(2):
            sv.forward_online_blocks(feats[0], blocks, tier)
        block_times = []
        for _ in range(3):
            st = sv.init_state(1, tier_frames=tier, max_tier_frames=tier, device=device)
            pos = 0
            for i, ln in enumerate(blocks):
                torch.cuda.synchronize() if device.startswith("cuda") else None
                t0 = time.perf_counter()
                sv.forward_online(feats[:, pos : pos + ln], st, is_final=(i == len(blocks) - 1))
                torch.cuda.synchronize() if device.startswith("cuda") else None
                block_times.append((time.perf_counter() - t0) * 1e3)
                pos += ln
    audio_s = T * 0.060
    return dict(
        frames=T,
        audio_seconds=round(audio_s, 2),
        reference_seconds=round(ref_s, 4),
        reference_rtf=round(ref_s / audio_s, 4),
        online_block_ms_mean=round(statistics.mean(block_times), 2),
        online_block_ms_p50=round(statistics.median(block_times), 2),
        online_block_ms_p90=round(sorted(block_times)[int(0.9 * len(block_times)) - 1], 2),
        online_blocks_per_second=round(1000 / statistics.mean(block_times), 2),
        sig="INFO",
    )


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default=None)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--tier-ms", type=int, default=660, choices=[300, 660, 960])
    ap.add_argument("--frames", type=int, default=120, help="frames for --random")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--checks", default="fidelity,equiv,leak,grad,switch,timing")
    args = ap.parse_args()

    setup_determinism()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    tier = args.tier_ms // 60
    sv = load_streaming_sensevoice(args.model_dir, device=device, keep_task_embedding=True, verbose=False)
    sv.eval()
    print(f"model loaded on {device}; tier={tier} frames ({args.tier_ms} ms)")

    if args.audio:
        feats, T = load_features(args.audio, args.model_dir)
        source = dict(audio=args.audio, n_frames=T)
    else:
        T = args.frames
        feats = torch.randn(1, T, 560, device=device)
        source = dict(random=True, n_frames=T)
    feats = feats.to(device)
    blocks = make_blocks(T, tier)
    print(f"features {tuple(feats.shape)} -> blocks {blocks}")

    results = dict(
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        device=device,
        source=source,
        tier_ms=args.tier_ms,
        tier_frames=tier,
        blocks=blocks,
        model_info=sv.info,
        determinism="tf32 off, cudnn benchmark off, cudnn deterministic on",
    )
    checks = set(args.checks.split(","))
    if "fidelity" in checks:
        results["fidelity_full_vs_original"] = check_fidelity(sv, feats, device)
        print("fidelity:", results["fidelity_full_vs_original"])
    if "equiv" in checks:
        results["reference_vs_online"] = check_equivalence(sv, feats, blocks, tier, device)
        r = results["reference_vs_online"]
        print(f"equivalence {r['sig']}: hidden max={r['hidden']['max']:.3e} "
              f"ctc max={r['ctc']['max']:.3e} argmax_equal={r['ctc_argmax_all_equal']}")
    if "leak" in checks:
        results["leakage"] = check_leakage(sv, feats, blocks, tier, device)
        print("leakage:", results["leakage"])
    if "grad" in checks:
        results["gradients"] = check_gradients(sv, feats, blocks, tier, device)
        print("gradients:", results["gradients"])
    if "switch" in checks:
        # 句内换档：先 960ms 后 300ms（缓存按最大档 16 帧保留）
        blocks_down = [16, 16] + [5] * 8 + [1]
        tiers_down = [16, 16] + [5] * 9
        results["tier_switch_down"] = check_tier_switch(
            sv, feats, blocks_down, tiers_down, max_tier=16, device=device
        )
        # 句内换档：先 300ms 后 960ms（缓存中历史不足 32 帧时用可用历史）
        blocks_up = [5] * 6 + [16, 16, 11]
        tiers_up = [5] * 6 + [16] * 3
        results["tier_switch_up"] = check_tier_switch(
            sv, feats, blocks_up, tiers_up, max_tier=16, device=device
        )
        print("tier_switch_down:", results["tier_switch_down"]["sig"],
              results["tier_switch_down"]["hidden"])
        print("tier_switch_up:", results["tier_switch_up"]["sig"],
              results["tier_switch_up"]["hidden"])
    if "timing" in checks:
        results["timing"] = check_timing(sv, feats, blocks, tier, device)
        print("timing:", results["timing"])

    sigs = [v.get("sig") for k, v in results.items() if isinstance(v, dict) and "sig" in v]
    results["overall"] = "PASS" if all(s in ("PASS", "INFO") for s in sigs) else "FAIL"
    print("overall:", results["overall"])
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        print("wrote", args.out)
    return 0 if results["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

