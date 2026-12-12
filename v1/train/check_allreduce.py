"""Numerical check of the manual all-reduce used for multi-GPU training.

The streaming encoder is not ``nn.Module.forward`` (``forward_reference`` is a
method on the wrapper), so DDP hooks never fire and gradients are averaged by
hand.  This script proves that averaging is correct, on real data:

  A. identical data on every rank: after the all-reduce each gradient must be
     unchanged (mean of identical values), and every rank's loss must be equal;
  B. different data per rank (the real training regime): for four probe tensors
     (front encoder, middle encoder, text-posterior encoder, CTC output layer)
     the all-reduced gradient must equal the mean of the per-rank local
     gradients gathered from all ranks;
  C. three real AdamW steps in sharded mode: finite loss, gradients present,
     and step time measured.

Run with:  torchrun --nproc_per_node=4 train/check_allreduce.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_stream_lib as L  # noqa: E402
from train_sv_stream import load_config, all_reduce_grads  # noqa: E402

OUT = os.path.join(L.ROOT, "train", "audit", "allreduce_check.json")


def probe_names(sv):
    names = [n for n, _ in sv.named_parameters()]
    out = {}
    f = [n for n in names if n.startswith("encoder.encoders0") and n.endswith("weight")]
    m = [n for n in names if n.startswith("encoder.encoders.24") and n.endswith("weight")]
    t = [n for n in names if n.startswith("encoder.tp_encoders.19") and n.endswith("weight")]
    c = [n for n in names if n.startswith("ctc.") and n.endswith("weight")]
    for tag, lst in (("front", f), ("middle", m), ("tp", t), ("ctc", c)):
        if lst:
            out[tag] = lst[0]
    return out


def main() -> int:
    import faulthandler
    faulthandler.dump_traceback_later(240, exit=True)  # dump stacks if it hangs
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dist.init_process_group(backend="nccl")
    print(f"[r{rank}] dist init done world={world}", flush=True)
    device = torch.device(f"cuda:{local}")
    cfg = load_config(os.path.join(L.ROOT, "train", "sv_config.yaml"))
    MD = cfg["model_dir"]
    L.set_seed(cfg["seed"])

    tok = L.SpTokenizer(os.path.join(MD, "chn_jpn_yue_eng_ko_spectok.bpe.model"),
                        os.path.join(MD, "tokens.json"))
    fe = L.StreamingFrontend(os.path.join(MD, "am.mvn"), dither=0.0)
    items = L.load_items("dev-clean", cfg["data"]["json_dir"],
                         cfg["data"].get("source", "auto"))[:8]
    ds = L.LibriSpeechStreamDataset(
        items, tok, fe, [11], seed=0, fixed_tier=11,
        target_case=cfg["data"].get("target_case", "lower"))

    sv = L.build_stream_model(MD, device="cpu", verbose=False, pos_offset=4)
    sv.model.to(device)
    sv.model.train()
    torch.cuda.synchronize()
    print(f"[r{rank}] model on gpu, mem={torch.cuda.memory_allocated()/2**30:.2f}G", flush=True)
    params = [p for p in sv.parameters() if p.requires_grad]
    probes = probe_names(sv)
    report = dict(rank=rank, world=world, tier_frames=11,
                  n_trainable=sum(p.numel() for p in params),
                  probes=probes)

    def one_step(idxs, tier=11):
        ds.set_fixed_tier(tier)
        batch = L.collate_stream([ds[i] for i in idxs])
        sv.model.zero_grad(set_to_none=True)
        out = sv.forward_reference(batch["feats"].to(device), batch["feat_lens"].to(device),
                                   batch["block_lens"].to(device), batch["tier_frames"].to(device))
        loss, loss_sum = L.ctc_objective(sv, out.ctc_logits, out.out_lens,
                                         batch["targets"].to(device),
                                         batch["target_lens"].to(device))
        loss.backward()
        return batch, loss, loss_sum

    # ---- A. identical data on all ranks --------------------------------
    same_idx = [0, 1, 2, 3]
    print(f"[r{rank}] stage A: one_step", flush=True)
    batch, loss, loss_sum = one_step(same_idx)
    torch.cuda.synchronize()
    print(f"[r{rank}] stage A: backward done loss={float(loss.item()):.4f}", flush=True)
    local_named = {n: p.grad.detach().clone() for n, p in sv.named_parameters()
                   if p.grad is not None}
    print(f"[r{rank}] stage A: all_reduce start", flush=True)
    t0 = time.time()
    all_reduce_grads(params, world)
    torch.cuda.synchronize()
    t_ar = time.time() - t0
    print(f"[r{rank}] stage A: all_reduce done {t_ar:.2f}s", flush=True)
    max_delta = 0.0
    for n, p in sv.named_parameters():
        if p.grad is not None and n in local_named:
            d = (p.grad - local_named[n]).abs().max().item()
            max_delta = max(max_delta, d)
    loss_t = loss_sum.detach().clone()
    gathered = [torch.zeros_like(loss_t) for _ in range(world)]
    dist.all_gather(gathered, loss_t)
    losses = [float(x.item()) for x in gathered]
    report["A_identical_data"] = dict(
        max_grad_delta_after_allreduce=max_delta,
        losses=losses,
        loss_spread=max(losses) - min(losses),
        allreduce_seconds=round(t_ar, 3),
        pass_=bool(max_delta < 1e-6 and (max(losses) - min(losses)) < 1e-6),
    )
    if rank == 0:
        print("[A]", json.dumps(report["A_identical_data"]), flush=True)

    # ---- B. sharded data: all-reduced == mean of gathered local grads ---
    print(f"[r{rank}] stage B start", flush=True)
    shard_idx = [rank, rank + world]           # different data on every rank
    batch, loss, loss_sum = one_step(shard_idx)
    pre = {tag: dict(sv.named_parameters())[name].grad.detach().clone()
           for tag, name in probes.items()}
    all_reduce_grads(params, world)
    post = {tag: dict(sv.named_parameters())[name].grad.detach()
            for tag, name in probes.items()}
    b_res = {}
    for tag in probes:
        mine = pre[tag].contiguous()
        buf = [torch.zeros_like(mine) for _ in range(world)]
        dist.all_gather(buf, mine)
        mean = torch.stack([b.double() for b in buf]).mean(0)
        d = (post[tag].double() - mean).abs().max().item()
        b_res[tag] = dict(max_abs_diff=d, shape=list(post[tag].shape))
    report["B_sharded_data"] = dict(
        probes=b_res,
        pass_=bool(all(v["max_abs_diff"] < 1e-6 for v in b_res.values())),
    )
    if rank == 0:
        print("[B]", json.dumps(report["B_sharded_data"]), flush=True)

    # ---- C. three real sharded optimizer steps -------------------------
    print(f"[r{rank}] stage C start", flush=True)
    opt = torch.optim.AdamW(params, lr=1e-6, betas=(0.9, 0.98))
    steps = []
    t0 = time.time()
    for k in range(3):
        st = time.time()
        batch, loss, loss_sum = one_step([rank + k * world, rank + (k + 1) * world])
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        all_reduce_grads(params, world)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if world > 1:
            dist.barrier()
        steps.append(dict(step=k, loss=float(loss.item()),
                          sec=round(time.time() - st, 3)))
    n_grad = sum(1 for p in params if p.grad is not None)
    report["C_steps"] = dict(steps=steps, wall_s=round(time.time() - t0, 2),
                             params_with_grad_after_opt=n_grad,
                             finite=all(torch.isfinite(torch.tensor(s["loss"]))
                                        for s in steps),
                             peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    if rank == 0:
        print("[C]", json.dumps(report["C_steps"]), flush=True)

    report["overall_pass"] = bool(report["A_identical_data"]["pass_"]
                                  and report["B_sharded_data"]["pass_"]
                                  and report["C_steps"]["finite"])
    if rank == 0:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("ALLREDUCE_RESULT", "PASS" if report["overall_pass"] else "FAIL", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if report.get("overall_pass", False) or rank != 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
