"""Small-sample smoke test for the streaming SenseVoice fine-tuning stack.

Runs, in one job, the acceptance items Agent C owns for this round:

  A. three evaluation tiers (300 / 660 / 960 ms = 5 / 11 / 16 frames) each do a
     real forward AND backward, with finite loss and non-None gradients;
  B. a short tail block (last block < tier) trains normally, including the
     degenerate 1-frame tail;
  C. the loss is finite and decreases on a 32-utterance sample;
  D. per-utterance tier sampling is stable inside one epoch and re-samples on
     the next epoch (the "same tier for the whole sentence" contract);
  E. a checkpoint saves, reloads into a fresh model, reproduces the same CTC
     logits, and resumes training with optimizer state and step counter.

Writes ``train/smoke/smoke_report.json`` plus a human-readable summary.
Everything runs through Agent B's ``forward_reference`` / ``ctc_loss`` and the
real trainer helpers, so a pass here exercises the exact training path.

    python train/smoke_test.py --config train/sv_config.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_stream_lib as L  # noqa: E402
from train_sv_stream import load_config, lr_at  # noqa: E402


def make_ds(cfg: Dict, tok, fe, subset: str, tiers: List[int], seed: int,
            limit: int = 0, fixed_tier=None):
    items = L.load_items(subset, cfg["data"]["json_dir"], cfg["data"].get("source", "auto"))
    if limit and len(items) > limit:
        import random
        rng = random.Random(seed)
        items = rng.sample(items, limit)
    return L.LibriSpeechStreamDataset(
        items, tok, fe, tiers, seed=seed,
        min_frames=cfg["data"]["min_frames"], max_frames=cfg["data"]["max_frames"],
        fixed_tier=fixed_tier)


def batch_from(ds, idxs: List[int]) -> dict:
    return L.collate_stream([ds[i] for i in idxs])


def fwd_bwd(sv, batch, device, amp_dtype, use_amp):
    sv.model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        out = sv.forward_reference(
            batch["feats"].to(device), batch["feat_lens"].to(device),
            batch["block_lens"].to(device), batch["tier_frames"].to(device),
            with_ctc=True)
        loss, loss_sum = L.ctc_objective(sv, out.ctc_logits, out.out_lens,
                                         batch["targets"].to(device),
                                         batch["target_lens"].to(device))
    loss.backward()
    return out, loss, loss_sum


def grad_stats(sv) -> Dict[str, float]:
    stats = {}
    for name, p in sv.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        if name.startswith("encoder.encoders0"):
            k = "front"
        elif name.startswith("encoder.encoders.") and int(name.split(".")[2]) >= 45:
            k = "back"
        elif name.startswith("encoder.tp_encoders."):
            k = "tp"
        elif name.startswith("ctc."):
            k = "ctc"
        else:
            continue
        stats.setdefault(k, 0.0)
        stats[k] += float(g.double().pow(2).sum().item())
    return {k: v ** 0.5 for k, v in stats.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-train", type=int, default=32)
    ap.add_argument("--n-val", type=int, default=12)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if cfg["train"]["precision"] == "bf16" else torch.float16
    use_amp = cfg["train"]["precision"] in ("bf16", "fp16") and device.type == "cuda"
    seed = cfg["seed"]
    L.set_seed(seed)
    t_start = time.time()
    checks: Dict[str, dict] = {}

    def check(name: str, ok: bool, **detail) -> None:
        checks[name] = dict(ok=bool(ok), **detail)
        print(f"[check] {name:38s} {'PASS' if ok else 'FAIL'}  "
              f"{json.dumps(detail, ensure_ascii=False)[:220]}", flush=True)

    # ---- model + data ---------------------------------------------------
    t0 = time.time()
    sv = L.build_stream_model(cfg["model_dir"], device="cpu", verbose=False,
                                pos_offset=cfg.get("model", {}).get("pos_offset", 4))
    sv.model.to(device)
    sv.model.train()
    load_s = time.time() - t0
    tok = L.SpTokenizer(os.path.join(cfg["model_dir"],
                                     "chn_jpn_yue_eng_ko_spectok.bpe.model"),
                        os.path.join(cfg["model_dir"], "tokens.json"))
    fe = L.StreamingFrontend(os.path.join(cfg["model_dir"], "am.mvn"),
                             dither=cfg["data"]["dither"])
    ds = make_ds(cfg, tok, fe, "train-clean-100", [5, 11, 16], seed, args.n_train)
    trainable = [p for p in sv.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.98),
                                  weight_decay=0.0)
    print(f"[init] model load {load_s:.1f}s  trainable utts {len(ds)}  "
          f"device {device}", flush=True)

    # ---- A. three tiers forward + backward ------------------------------
    tier_rows = []
    rng = torch.Generator().manual_seed(seed)
    for tier in (5, 11, 16):
        ds.set_fixed_tier(tier)
        idxs = list(range(min(args.batch_size, len(ds))))
        batch = batch_from(ds, idxs)
        out, loss, loss_sum = fwd_bwd(sv, batch, device, amp_dtype, use_amp)
        gs = grad_stats(sv)
        blocks_ok = bool((batch["block_lens"].sum(1) == batch["feat_lens"]).all())
        tails = []
        for b in range(len(idxs)):
            bl = batch["block_lens"][b]
            bl = bl[bl > 0].tolist()
            tails.append(bl[-1] if bl else 0)
        row = dict(tier_frames=tier, tier_ms=tier * 60,
                   loss=float(loss.item()), loss_finite=bool(torch.isfinite(loss_sum)),
                   loss_requires_grad=bool(loss.requires_grad),
                   hidden_shape=list(out.hidden.shape),
                   ctc_shape=list(out.ctc_logits.shape),
                   block_sum_ok=blocks_ok, tails=tails,
                   grad_norms={k: round(v, 6) for k, v in gs.items()})
        tier_rows.append(row)
        ok = (row["loss_finite"] and row["loss"] > 0 and blocks_ok and
              all(v > 0 for v in gs.values()) and set(gs) == {"front", "back", "tp", "ctc"})
        check(f"A:tier_{tier * 60}ms_fwd_bwd", ok, **{k: row[k] for k in
              ("loss", "grad_norms", "ctc_shape", "block_sum_ok", "tails")})
    sv.model.zero_grad(set_to_none=True)
    ds.set_fixed_tier(None)

    # ---- B. short tail block -------------------------------------------
    ds.set_fixed_tier(16)
    tail_idx, tail_len, tail_total = None, 0, 0
    for i in range(len(ds)):
        t = L.est_feat_frames(ds.items[i]["num_samples"])
        tail = t - 16 * (t // 16)
        if 1 <= tail <= 15:
            tail_idx, tail_len, tail_total = i, tail, t
            if tail == 1:
                break
    if tail_idx is None:
        check("B:short_tail_block", False, reason="no utt with non-multiple-of-16 frames")
    else:
        batch = batch_from(ds, [tail_idx])
        out, loss, loss_sum = fwd_bwd(sv, batch, device, amp_dtype, use_amp)
        bl = batch["block_lens"][0]
        bl = bl[bl > 0].tolist()
        gs = grad_stats(sv)
        ok = (bl[-1] == tail_len and bl[-1] < 16 and sum(bl) == tail_total and
              bool(torch.isfinite(loss_sum)) and loss.item() > 0 and
              all(v > 0 for v in gs.values()))
        check("B:short_tail_block", ok,
              utt=ds.items[tail_idx]["utt_id"], total_frames=tail_total,
              tail_frames=tail_len, blocks=bl,
              loss=round(float(loss.item()), 6),
              grad_norms={k: round(v, 6) for k, v in gs.items()})
    sv.model.zero_grad(set_to_none=True)
    ds.set_fixed_tier(None)

    # ---- F. validation / WER on the PRETRAINED weights ------------------
    # Runs before any optimiser step: a broken frontend, tokenizer, decode or
    # streaming mask shows up as ~100% WER here.
    from train_sv_stream import evaluate
    t_val = time.time()
    val = evaluate(sv, cfg, device, rank=0, max_utts=args.n_val)
    cells = {k: dict(utts=v["utts"], wer=round(v["wer"], 2))
             for k, v in val["cells"].items()}
    ok_f = (val["mean_wer"] is not None and 0.0 <= val["mean_wer"] < 100.0
            and len(val["cells"]) == len(cfg["data"]["dev_subsets"]) * len(cfg["val"]["tiers_frames"])
            and all(v["utts"] > 0 for v in val["cells"].values()))
    check("F:validation_wer_pretrained", ok_f,
          mean_wer=round(val["mean_wer"], 2) if val["mean_wer"] is not None else None,
          cells=cells, wall_s=round(time.time() - t_val, 1))

    # ---- C. loss decreases on the small sample --------------------------
    ds.set_epoch(0)
    lengths = [ds.items[i]["t_est"] for i in range(len(ds))]
    sampler = L.BucketBatchSampler(lengths, args.batch_size, seed=seed,
                                   epoch=0, drop_last=True)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=L.collate_stream)
    warmup, total = 5, args.steps
    losses: List[float] = []
    t0 = time.time()
    step = 0
    while step < args.steps:
        for batch in loader:
            for gp in optimizer.param_groups:
                gp["lr"] = lr_at(step, args.lr, warmup, total, 0.1)
            _, loss, loss_sum = fwd_bwd(sv, batch, device, amp_dtype, use_amp)
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.item()))
            step += 1
            if step >= args.steps:
                break
    train_s = time.time() - t0
    head = sum(losses[:5]) / 5.0
    tail = sum(losses[-5:]) / 5.0
    check("C:loss_decreases", tail < head * 0.8,
          first5_mean=round(head, 5), last5_mean=round(tail, 5),
          ratio=round(tail / max(head, 1e-9), 4),
          min=round(min(losses), 5), max=round(max(losses), 5),
          steps=step, wall_s=round(train_s, 1),
          losses=[round(x, 5) for x in losses])

    # ---- D. tier sampling contract -------------------------------------
    ds.set_epoch(0)
    t_a = [ds.tier_for(i) for i in range(min(6, len(ds)))]
    t_b = [ds.tier_for(i) for i in range(min(6, len(ds)))]
    ds.set_epoch(1)
    t_c = [ds.tier_for(i) for i in range(min(6, len(ds)))]
    same_epoch = t_a == t_b
    changed = t_a != t_c
    check("D:tier_sampling_contract", same_epoch and changed and
          all(5 <= x <= 16 for x in t_a + t_c),
          epoch0=t_a, epoch0_repeat=t_b, epoch1=t_c,
          stable_within_epoch=same_epoch, resampled_next_epoch=changed)

    # ---- E. checkpoint save / reload / resume ---------------------------
    ck_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "smoke", "smoke_ckpt.pt")
    os.makedirs(os.path.dirname(ck_path), exist_ok=True)
    fixed_batch = batch_from(ds, list(range(min(args.batch_size, len(ds)))))
    sv.model.eval()
    with torch.no_grad():
        ref_out = sv.forward_reference(fixed_batch["feats"].to(device),
                                       fixed_batch["feat_lens"].to(device),
                                       fixed_batch["block_lens"].to(device),
                                       fixed_batch["tier_frames"].to(device))
        ref_logits = ref_out.ctc_logits.float().cpu()
    sv.model.train()
    L.save_checkpoint(ck_path, dict(
        model=sv.model.state_dict(), optimizer=optimizer.state_dict(),
        epoch=0, global_step=step, best=dict(metric=1.0, epoch=0, step=step),
        config=cfg, torch_rng=torch.get_rng_state(),
        numpy_rng=__import__("numpy").random.get_state(),
        python_rng=__import__("random").getstate()))

    sv2 = L.build_stream_model(cfg["model_dir"], device="cpu", verbose=False,
                                pos_offset=cfg.get("model", {}).get("pos_offset", 4))
    ck = L.load_checkpoint(ck_path, map_location="cpu")
    missing, unexpected = sv2.model.load_state_dict(ck["model"], strict=True)
    sv2.model.to(device)
    sv2.model.eval()
    with torch.no_grad():
        new_out = sv2.forward_reference(fixed_batch["feats"].to(device),
                                        fixed_batch["feat_lens"].to(device),
                                        fixed_batch["block_lens"].to(device),
                                        fixed_batch["tier_frames"].to(device))
        new_logits = new_out.ctc_logits.float().cpu()
    sv2.model.train()
    max_diff = float((ref_logits - new_logits).abs().max())
    same_step = int(ck["global_step"]) == step
    opt2 = torch.optim.AdamW([p for p in sv2.parameters() if p.requires_grad],
                             lr=args.lr, betas=(0.9, 0.98))
    opt2.load_state_dict(ck["optimizer"])
    n_state = len(opt2.state)
    check("E:checkpoint_reload", max_diff < 1e-4 and same_step,
          max_logit_diff=max_diff, step_saved=int(ck["global_step"]),
          step_now=step, optimizer_states=n_state, missing=missing,
          unexpected=unexpected)
    # resume one real step from the reloaded checkpoint
    sv2.model.zero_grad(set_to_none=True)
    _, loss_r, _ = fwd_bwd(sv2, fixed_batch, device, amp_dtype, use_amp)
    torch.nn.utils.clip_grad_norm_([p for p in sv2.parameters() if p.requires_grad], 5.0)
    opt2.step()
    check("E:resume_step", bool(torch.isfinite(loss_r)) and float(loss_r) > 0,
          resumed_loss=round(float(loss_r.item()), 5))


    # ---- summary --------------------------------------------------------
    all_ok = all(c["ok"] for c in checks.values())
    report = dict(all_ok=all_ok, checks=checks, tiers=tier_rows,
                  load_s=round(load_s, 1), train_s=round(train_s, 1),
                  total_s=round(time.time() - t_start, 1),
                  device=str(device), torch=torch.__version__,
                  precision=cfg["train"]["precision"],
                  n_train_utts=len(ds), frontend_backend=fe.backend,
                  params_trainable=sum(p.numel() for p in sv.parameters()),
                  finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "smoke", "smoke_report.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"[smoke] all_ok={all_ok}  report={out}  "
          f"total={report['total_s']}s", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())



