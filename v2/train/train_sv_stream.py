"""Streaming SenseVoice-small full-parameter fine-tuning entry point (Agent C).

One command reproduces a run:

    python train/train_sv_stream.py --config train/sv_config.yaml

Everything that defines the run (block-length sampling distribution, effective
batch, learning rate, precision, seed, checkpoint path, model-selection rule)
lives in the YAML config and is snapshotted into every checkpoint.

Training objective
------------------
Each recording is cut into contiguous blocks of C = 60*k ms (k = tier frames,
sampled once per recording per epoch).  Agent B's ``forward_reference`` returns
the hidden states / CTC logits of every frame with the streaming visibility
rules; the per-block *new* CTC scores are exactly the concatenation of the
per-frame outputs, so one whole-sentence CTC loss is computed after the whole
recording has been encoded.  Historical frames never re-enter the loss.  The
word timestamps are not used by the objective (v1 = whole-sentence CTC); they
are carried through the dataset for output-timing analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_stream_lib as L  # noqa: E402


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
DEFAULTS: Dict = {
    "run_name": "sv_stream_full_v1",
    "seed": 20261125,
    "model_dir": "assets/SenseVoiceSmall",
    "data": {
        "json_dir": "assets/word-timestamps/json",
        "train_subsets": ["train-clean-100", "train-clean-360", "train-other-500"],
        "dev_subsets": ["dev-clean", "dev-other"],
        "tier_frames": {"choices": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
                        "probs": "uniform"},
        "min_frames": 8,
        "max_frames": 900,
        "dither": 0.0,
        "num_workers": 6,
    },
    "train": {
        "epochs": 20,
        "batch_size": 8,
        "grad_accum": 1,
        "lr": 5.0e-5,
        "min_lr_ratio": 0.1,
        "weight_decay": 0.01,
        "grad_clip": 5.0,
        "warmup_steps": 2000,
        "precision": "bf16",
        "log_every_steps": 20,
        "max_steps": None,
    },
    "val": {
        "tiers_frames": [5, 11, 16],
        "batch_size": 8,
        "every_epochs": 1,
        "max_utts": 0,
        "first_epoch": 0,
    },
    "selection": {
        "metric": "mean_wer_over_dev_subsets_x_tiers",
        "tiers_ms": [300, 660, 960],
    },
    "ckpt": {
        "dir": "runs/v2",
        "save_every_steps": 2000,
        "keep_last": 2,
    },
}


def deep_update(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(path: str) -> Dict:
    import yaml
    with open(path, "r", encoding="utf-8") as fh:
        user = yaml.safe_load(fh) or {}
    cfg = deep_update(DEFAULTS, user)
    cfg["model_dir"] = os.environ.get("SV_MODEL_DIR", cfg["model_dir"])
    cfg["data"]["json_dir"] = os.environ.get("SV_TIMESTAMP_DIR", cfg["data"]["json_dir"])
    tiers = cfg["data"]["tier_frames"]["choices"]
    if cfg["data"]["tier_frames"].get("probs", "uniform") == "uniform":
        n = len(tiers)
        cfg["data"]["tier_frames"]["probs_uniform_each"] = 1.0 / n
    return cfg


# ---------------------------------------------------------------------------
# distributed helpers (manual gradient averaging; the streaming forward is not
# nn.Module.forward, so DDP's hooks would never fire)
# ---------------------------------------------------------------------------
def dist_info():
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", "0"))
        return rank, world, local
    return 0, 1, 0


def all_reduce_grads(params: Sequence[torch.nn.Parameter], world: int) -> None:
    """Average gradients across ranks with ONE coalesced collective.

    The streaming forward is not ``nn.Module.forward``, so DDP hooks never fire.
    A per-parameter loop (916 small all-reduces) was found to hang on this
    cluster's A10/NCCL setup at the first step, so all gradients are flattened
    into a single contiguous buffer, reduced once, scaled by 1/world and copied
    back.  This is also faster (one NCCL message instead of 916).
    """
    import torch.distributed as dist
    if world <= 1:
        return
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.mul_(1.0 / world)
    off = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[off:off + n].view_as(g))
        off += n
    del flat


# ---------------------------------------------------------------------------
# lr schedule
# ---------------------------------------------------------------------------
def lr_at(step: int, base_lr: float, warmup: int, total: int, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if total <= warmup:
        return base_lr
    frac = min(1.0, max(0.0, (step - warmup) / float(total - warmup)))
    return base_lr * (1.0 - (1.0 - min_ratio) * frac)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(sv, cfg: Dict, device: torch.device, rank: int = 0,
             max_utts: int = 0) -> Dict:
    """WER per (dev subset x val tier) using greedy CTC decoding."""
    was_training = sv.model.training
    sv.model.eval()
    results: Dict = {"cells": {}, "mean_wer": None}
    frontend = L.StreamingFrontend(
        os.path.join(cfg["model_dir"], "am.mvn"), dither=cfg["data"]["dither"])
    tokenizer = L.SpTokenizer(
        os.path.join(cfg["model_dir"], "chn_jpn_yue_eng_ko_spectok.bpe.model"),
        os.path.join(cfg["model_dir"], "tokens.json"))
    cells_wers: List[float] = []
    for subset in cfg["data"]["dev_subsets"]:
        items = L.load_items(subset, cfg["data"]["json_dir"], cfg["data"].get("source", "auto"))
        if max_utts and len(items) > max_utts:
            rng = random.Random(cfg["seed"])
            items = rng.sample(items, max_utts)
        for tier in cfg["val"]["tiers_frames"]:
            ds = L.LibriSpeechStreamDataset(
                items, tokenizer, frontend, [tier], seed=cfg["seed"],
                min_frames=cfg["data"]["min_frames"],
                max_frames=cfg["data"]["max_frames"],
                fixed_tier=tier, dither=cfg["data"]["dither"],
                            target_case=cfg["data"].get("target_case", "lower"))
            sampler = L.BucketBatchSampler(
                [it["t_est"] for it in ds.items], cfg["val"]["batch_size"],
                seed=cfg["seed"], epoch=0)
            loader = DataLoader(ds, batch_sampler=sampler,
                                collate_fn=L.collate_stream,
                                num_workers=cfg["data"]["num_workers"],
                                pin_memory=True)
            err = tot = 0
            t0 = time.time()
            for batch in loader:
                out = sv.forward_reference(
                    batch["feats"].to(device), batch["feat_lens"].to(device),
                    batch["block_lens"].to(device), batch["tier_frames"].to(device),
                    with_ctc=True,
                    attention_mode=cfg.get("model", {}).get("attention_mode", "causal"))
                ids = out.ctc_logits.argmax(-1).cpu().tolist()
                for b, ref_txt in enumerate(batch["transcripts"]):
                    n = int(batch["feat_lens"][b])
                    hyp = L.normalize_hyp(
                        tokenizer.decode(L.greedy_decode(ids[b][:n])))
                    ref = L.normalize_hyp(L.norm_text(ref_txt))
                    e, r = L.words_wer(ref, hyp)
                    err += e
                    tot += r
            wer = 100.0 * err / max(1, tot)
            key = f"{subset}@{tier * 60}ms"
            results["cells"][key] = dict(
                subset=subset, tier_frames=tier, tier_ms=tier * 60,
                utts=len(ds.items), ref_words=tot, errors=err, wer=wer,
                wall_s=round(time.time() - t0, 1))
            cells_wers.append(wer)
            if rank == 0:
                print(f"[val] {key:24s} utts={len(ds.items):5d} "
                      f"WER={wer:6.2f}%  ({time.time()-t0:.0f}s)", flush=True)
    if cells_wers:
        results["mean_wer"] = float(sum(cells_wers) / len(cells_wers))
    if was_training:
        sv.model.train()
    return results



# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    import faulthandler
    _trace = os.environ.get("C_TRACE_TIMEOUT")   # opt-in debug watchdog only
    if _trace:
        faulthandler.dump_traceback_later(int(_trace), exit=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-weights", default=None,
                    help="load model weights only and reset optimizer/step/epoch")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit-train-utts", type=int, default=0)
    ap.add_argument("--limit-val-utts", type=int, default=0)
    ap.add_argument("--val-first-epoch", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--save-every-steps", type=int, default=None,
                    help="override ckpt.save_every_steps (0 disables step snapshots)")
    ap.add_argument("--train-subsets", type=str, default=None,
                    help="comma separated subsets, e.g. train-clean-100")
    ap.add_argument("--tier-frames", type=str, default=None,
                    help="fix the block tier instead of sampling 5..16, e.g. 11 for 660ms")
    ap.add_argument("--val-tiers", type=str, default=None,
                    help="comma separated val tiers in frames, e.g. 11")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--log-every-steps", type=int, default=None)
    ap.add_argument("--l2-epochs", type=str, default=None,
                    help="comma separated 1-based epochs that run full-dev L2 validation")
    ap.add_argument("--l2-max-utts", type=int, default=None,
                    help="L2 sample size (0 = full dev)")
    ap.add_argument("--stop-after-epoch", type=int, default=None,
                    help="finish this epoch index (1-based) then stop; keeps the LR schedule of --epochs")
    args = ap.parse_args()

    if args.resume and args.init_weights:
        ap.error("--resume and --init-weights are mutually exclusive")

    cfg = load_config(args.config)
    if args.train_subsets:
        cfg["data"]["train_subsets"] = [x.strip() for x in args.train_subsets.split(",") if x.strip()]
    if args.tier_frames:
        tiers = [int(x) for x in str(args.tier_frames).split(",") if x.strip()]
        cfg["data"]["tier_frames"]["choices"] = tiers
    if args.val_tiers:
        cfg["val"]["tiers_frames"] = [int(x) for x in str(args.val_tiers).split(",") if x.strip()]
    if args.lr is not None:
        cfg["train"]["lr"] = float(args.lr)
    if args.warmup_steps is not None:
        cfg["train"]["warmup_steps"] = int(args.warmup_steps)
    if args.grad_accum is not None:
        cfg["train"]["grad_accum"] = int(args.grad_accum)
    if args.l2_epochs is not None:
        cfg["val"]["l2_epochs"] = [int(x) for x in str(args.l2_epochs).split(",") if x.strip()]
    if args.l2_max_utts is not None:
        cfg["val"]["l2_max_utts"] = int(args.l2_max_utts)
    # snapshot fidelity: record the *effective* checkpoint cadence, not the YAML default
    if args.save_every_steps is not None:
        cfg["ckpt"]["save_every_steps"] = int(args.save_every_steps)
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.max_steps:
        cfg["train"]["max_steps"] = args.max_steps
    if args.out_dir:
        cfg["ckpt"]["dir"] = args.out_dir
    if args.init_weights:
        cfg["init_weights"] = os.path.abspath(args.init_weights)
    if args.val_first_epoch:
        cfg["val"]["first_epoch"] = 0

    rank, world, local_rank = dist_info()
    _t0 = time.time()
    print(f"[stage r{rank}] dist_ready world={world} local={local_rank}", flush=True)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    L.set_seed(cfg["seed"] + rank)
    run_dir = os.path.join(cfg["ckpt"]["dir"], cfg["run_name"])
    if rank == 0:
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.snapshot.json"), "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2, ensure_ascii=False)

    def log(obj: dict) -> None:
        if rank != 0:
            return
        obj = dict(obj, time=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(os.path.join(run_dir, "train_log.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        print(json.dumps(obj, ensure_ascii=False), flush=True)

    # ---- data -----------------------------------------------------------
    tokenizer = L.SpTokenizer(
        os.path.join(cfg["model_dir"], "chn_jpn_yue_eng_ko_spectok.bpe.model"),
        os.path.join(cfg["model_dir"], "tokens.json"))
    frontend = L.StreamingFrontend(
        os.path.join(cfg["model_dir"], "am.mvn"), dither=cfg["data"]["dither"])
    items: List[dict] = []
    for subset in cfg["data"]["train_subsets"]:
        items.extend(L.load_items(subset, cfg["data"]["json_dir"], cfg["data"].get("source", "auto")))
    if args.limit_train_utts and len(items) > args.limit_train_utts:
        random.Random(cfg["seed"]).shuffle(items)
        items = items[:args.limit_train_utts]
    print(f"[stage r{rank}] items_loaded n={len(items)} t={time.time()-_t0:.1f}s",
          flush=True)
    ds = L.LibriSpeechStreamDataset(
        items, tokenizer, frontend, cfg["data"]["tier_frames"]["choices"],
        seed=cfg["seed"], min_frames=cfg["data"]["min_frames"],
        max_frames=cfg["data"]["max_frames"], dither=cfg["data"]["dither"],
                            target_case=cfg["data"].get("target_case", "lower"))
    n_total = len(ds.items)
    shard = list(range(rank, n_total, world))
    item_map = {i: ds.items[i] for i in range(n_total)}
    print(f"[stage r{rank}] dataset_ready kept={n_total} "
          f"t={time.time()-_t0:.1f}s", flush=True)
    log(dict(event="data", raw_utts=len(items), kept=n_total,
             rejected=ds.rejected, oov_pieces=tokenizer.n_oov,
             world=world, rank=rank, device=str(device)))
    if n_total == 0:
        raise SystemExit("no usable training utterances")

    # ---- model / optimiser ---------------------------------------------
    t0 = time.time()
    model_cfg = cfg.get("model", {})
    sv = L.build_stream_model(
        cfg["model_dir"], device="cpu", verbose=False,
        pos_offset=model_cfg.get("pos_offset", 4),
        attention_mode=model_cfg.get("attention_mode", "causal"),
        history_multiplier=model_cfg.get("history_multiplier", 2))
    sv.model.to(device)
    sv.model.train()
    groups = L.param_groups_report(sv)
    trainable = [p for p in sv.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in sv.parameters())
    frozen = [n for n, p in sv.named_parameters() if not p.requires_grad]
    print(f"[stage r{rank}] model_ready on {device} t={time.time()-_t0:.1f}s",
          flush=True)
    log(dict(event="model", params_total=n_all, params_trainable=n_train,
             frozen=frozen, groups=groups, load_s=round(time.time() - t0, 1)))
    log(dict(event="provenance",
             trainer=os.path.abspath(__file__),
             trainer_sha256=file_sha256(__file__),
             model_source=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "model", "streaming_sensevoice.py")),
             model_sha256=file_sha256(os.path.join(os.path.dirname(__file__), "..", "model", "streaming_sensevoice.py")),
             config=os.path.abspath(args.config),
             init_weights=(os.path.abspath(cfg.get("init_weights"))
                           if cfg.get("init_weights") and not args.resume else None)))

    optimizer = torch.optim.AdamW(trainable, lr=cfg["train"]["lr"],
                                  weight_decay=cfg["train"]["weight_decay"],
                                  betas=(0.9, 0.98))
    steps_per_epoch = math.ceil(len(shard) / (cfg["train"]["batch_size"] * cfg["train"]["grad_accum"]))
    total_steps = steps_per_epoch * cfg["train"]["epochs"]
    if cfg["train"]["max_steps"]:
        total_steps = min(total_steps, int(cfg["train"]["max_steps"]))

    start_epoch, global_step, best = 0, 0, dict(metric=float("inf"), epoch=-1, step=-1)
    # A resume is a complete training-state restore.  Configs retain the
    # v1 source path for provenance, but it must not be loaded on this path.
    init_weights = None if args.resume else cfg.get("init_weights")
    if init_weights:
        if not os.path.isfile(init_weights):
            raise FileNotFoundError(f"init weights not found: {init_weights}")
        expected_sha = cfg.get("init_weights_sha256")
        if expected_sha:
            actual_sha = file_sha256(init_weights)
            if actual_sha != str(expected_sha):
                raise RuntimeError(
                    f"init weights sha256 mismatch for {init_weights}: "
                    f"expected={expected_sha} actual={actual_sha}"
                )
        init_ck = L.load_checkpoint(init_weights, map_location="cpu")
        state = init_ck.get("model", init_ck.get("state_dict", init_ck))
        if not isinstance(state, dict):
            raise TypeError(f"unsupported weight-only checkpoint payload: {init_weights}")
        # Accept torchrun/DataParallel prefixes while retaining strict shape/key checks.
        state = {k.removeprefix("module."): v for k, v in state.items()}
        try:
            sv.model.load_state_dict(state, strict=True)
            missing, unexpected = [], []
        except RuntimeError as exc:
            raise RuntimeError(
                f"weight-only initialization mismatch for {init_weights}: {exc}"
            ) from exc
        log(dict(event="init_weights", path=os.path.abspath(init_weights),
                 sha256=file_sha256(init_weights),
                 source_epoch=init_ck.get("epoch"), source_step=init_ck.get("global_step"),
                 optimizer_reset=True, epoch=0, global_step=0,
                 best_metric=None))
    if args.resume:
        ck = L.load_checkpoint(args.resume, map_location="cpu")
        sv.model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        global_step = int(ck.get("global_step", 0))
        best = ck.get("best", best)
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["python_rng"])
        log(dict(event="resume", path=args.resume, epoch=start_epoch,
                 global_step=global_step, best=best))

    amp_dtype = torch.bfloat16 if cfg["train"]["precision"] == "bf16" else torch.float16
    use_amp = cfg["train"]["precision"] in ("bf16", "fp16") and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    def save(tag: str, epoch: int, step: int) -> str:
        path = os.path.join(run_dir, f"{tag}.pt")
        L.save_checkpoint(path, dict(
            model=sv.model.state_dict(), optimizer=optimizer.state_dict(),
            epoch=epoch, global_step=step, best=best, config=cfg,
            torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
            python_rng=random.getstate()))
        return path

    # ---- checkpoint cadence (lead requirement: never lose a whole epoch) ----
    save_every_steps = int(args.save_every_steps if args.save_every_steps is not None
                           else cfg["ckpt"].get("save_every_steps", 0) or 0)
    keep_last = int(cfg["ckpt"].get("keep_last", 3))
    step_ckpts: List[str] = []

    def save_step_ckpt(epoch: int, step: int) -> None:
        nonlocal step_ckpts
        p = save(f"step{step:07d}", epoch, step)
        step_ckpts.append(p)
        pruned = []
        while len(step_ckpts) > keep_last:
            old = step_ckpts.pop(0)
            try:
                os.remove(old)
                pruned.append(os.path.basename(old))
            except OSError:
                pass
        log(dict(event="ckpt", path=p, tag="step", step=step,
                 kept=[os.path.basename(x) for x in step_ckpts], pruned=pruned))

    def _sigterm(signum, frame):
        if rank == 0:
            save("sigterm", cur_epoch, global_step)
        sys.exit(0)
    try:
        signal.signal(signal.SIGTERM, _sigterm)
    except Exception:
        pass

    # ---- train loop ------------------------------------------------------
    run_loss_sum, run_denom, run_utts = 0.0, 0.0, 0
    last_gnorm = 0.0
    t_start = time.time()
    last_log_t = t_start
    last_log_step = global_step
    cur_epoch = start_epoch
    stopped = False
    for epoch in range(start_epoch, cfg["train"]["epochs"]):
        cur_epoch = epoch
        ds.set_epoch(epoch)
        lengths = [ds.items[i]["t_est"] for i in range(n_total)]
        sampler = L.BucketBatchSampler(
            [lengths[i] for i in shard], cfg["train"]["batch_size"],
            seed=cfg["seed"], epoch=epoch, drop_last=True)
        loader = DataLoader(ds, batch_sampler=shard_indices(sampler, shard),
                            collate_fn=L.collate_stream,
                            num_workers=cfg["data"]["num_workers"], pin_memory=True)
        optimizer.zero_grad(set_to_none=True)
        print(f"[stage r{rank}] loop_start epoch={epoch} "
              f"steps={len(loader)} t={time.time()-_t0:.1f}s", flush=True)
        for it, batch in enumerate(loader):
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = sv.forward_reference(
                    batch["feats"].to(device, non_blocking=True),
                    batch["feat_lens"].to(device),
                    batch["block_lens"].to(device),
                    batch["tier_frames"].to(device), with_ctc=True,
                    attention_mode=cfg.get("model", {}).get("attention_mode", "causal"))
                loss, loss_sum = L.ctc_objective(
                    sv, out.ctc_logits, out.out_lens,
                    batch["targets"].to(device), batch["target_lens"].to(device))
                scaled = loss / cfg["train"]["grad_accum"]
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            denom_b = float((batch["target_lens"] + 1).sum().item())
            run_loss_sum += float(loss_sum.item())
            run_denom += denom_b
            run_utts += len(batch["utt_ids"])

            if (it + 1) % cfg["train"]["grad_accum"] == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                if cfg["train"]["grad_clip"]:
                    last_gnorm = float(torch.nn.utils.clip_grad_norm_(
                        trainable, cfg["train"]["grad_clip"]))
                all_reduce_grads(trainable, world)
                for gp in optimizer.param_groups:
                    gp["lr"] = lr_at(global_step, cfg["train"]["lr"],
                                     cfg["train"]["warmup_steps"], total_steps,
                                     cfg["train"]["min_lr_ratio"])
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step == 1:
                    print(f"[stage r{rank}] first_step_done "
                          f"t={time.time()-_t0:.1f}s", flush=True)
                if (rank == 0 and save_every_steps and
                        global_step % save_every_steps == 0):
                    save_step_ckpt(epoch, global_step)
                if rank == 0 and global_step % cfg["train"]["log_every_steps"] == 0:
                    now = time.time()
                    win = max(1e-9, now - last_log_t)
                    win_steps = global_step - last_log_step
                    last_log_t, last_log_step = now, global_step
                    el = now - t_start
                    log(dict(event="step", epoch=epoch, step=global_step,
                             loss=run_loss_sum / max(1e-9, run_denom),
                             lr=optimizer.param_groups[0]["lr"],
                             utts=run_utts,
                             utt_per_s=round(run_utts / win, 2),
                             steps_per_s=round(win_steps / win, 4),
                             gnorm=round(last_gnorm, 4),
                             win_s=round(win, 1), total_s=round(el, 1),
                             peak_mem_gb=(round(torch.cuda.max_memory_allocated() / 2**30, 2)
                                          if device.type == "cuda" else None)))
                    run_loss_sum, run_denom, run_utts = 0.0, 0.0, 0
                if args.dry_run and global_step >= 2:
                    stopped = True
                    break
                if (cfg["train"]["max_steps"] and
                        global_step >= int(cfg["train"]["max_steps"])):
                    stopped = True
                    break
        # ---- epoch-end validation / checkpointing (L1 every epoch, L2 at 4/8/12/end)
        do_val = (epoch % max(1, int(cfg["val"]["every_epochs"])) == 0)
        if rank == 0 and do_val:
            t_val = time.time()
            l1_max = int(args.limit_val_utts) if args.limit_val_utts else \
                int(cfg["val"].get("max_utts", 400) or 0)
            l1 = evaluate(sv, cfg, device, rank, l1_max)
            l2_epochs = set(int(x) for x in cfg["val"].get("l2_epochs", []) or [])
            is_l2 = (epoch + 1) in l2_epochs or (epoch + 1) == int(cfg["train"]["epochs"])
            l2 = None
            if is_l2:
                l2 = evaluate(sv, cfg, device, rank,
                              int(cfg["val"].get("l2_max_utts", 0) or 0))
            metric = l2["mean_wer"] if l2 is not None else None
            log(dict(event="val", epoch=epoch, step=global_step,
                     l1_metric=l1["mean_wer"], l1_cells=l1["cells"],
                     is_l2=bool(is_l2),
                     l2_metric=(l2["mean_wer"] if l2 is not None else None),
                     l2_cells=(l2["cells"] if l2 is not None else None),
                     metric=l1["mean_wer"], cells=l1["cells"],
                     wall_s=round(time.time() - t_val, 1)))
            # best.pt is selected on the L2 six-cell mean only (lead rule)
            improved = metric is not None and metric < best["metric"]
            if improved:
                best = dict(metric=metric, epoch=epoch, step=global_step)
            last = save("last", epoch, global_step)
            log(dict(event="ckpt", path=last, tag="last", epoch=epoch,
                     step=global_step, improved=improved, best=best))
            if improved:
                bestp = save("best", epoch, global_step)
                log(dict(event="ckpt", path=bestp, tag="best", metric=metric))
        if world > 1:
            import torch.distributed as dist
            dist.barrier()
        if (args.stop_after_epoch is not None
                and epoch + 1 >= int(args.stop_after_epoch)):
            log(dict(event="stop_after_epoch", epoch=epoch,
                     step=global_step)) if rank == 0 else None
            stopped = True
        if stopped:
            break

    # ---- final save ------------------------------------------------------
    if rank == 0:
        log(dict(event="train_end", epoch=cur_epoch, step=global_step,
                 wall_s=round(time.time() - t_start, 1), best=best,
                 peak_mem_gb=(round(torch.cuda.max_memory_allocated() / 2**30, 2)
                              if device.type == "cuda" else None),
                 peak_mem_reserved_gb=(round(torch.cuda.max_memory_reserved() / 2**30, 2)
                                       if device.type == "cuda" else None)))
        last = save("last", cur_epoch, global_step)
        log(dict(event="ckpt", path=last, tag="last"))
    return 0


def shard_indices(sampler, shard):
    """Wrap a batch sampler over local shard positions to dataset indices."""
    class _Sharded:
        def __iter__(self):
            for batch in sampler:
                yield [shard[j] for j in batch]

        def __len__(self):
            return len(sampler)
    return _Sharded()


if __name__ == "__main__":
    raise SystemExit(main())

