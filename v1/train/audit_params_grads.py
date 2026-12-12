"""Parameter / gradient / optimizer audit for streaming SenseVoice fine-tuning.

Answers, with evidence rather than assertion:
  1. how many parameters are kept, how many are trainable, and in which blocks;
  2. whether any retained parameter is frozen (requires_grad=False) or missing
     from the optimizer;
  3. whether the differentiable path is intact: every retained parameter must
     receive a non-None, finite gradient from one whole-sentence CTC loss, and
     the static source scan must not find detach/no_grad/inference_mode inside
     the training forward;
  4. that an actual AdamW step changes the front encoder block, the back
     encoder block, the text-posterior block and the CTC output layer.

Writes ``train/audit/param_grad_audit.json``.  Run in the image on a GPU:

    python train/audit_params_grads.py --config train/sv_config.yaml
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_stream_lib as L  # noqa: E402
from train_sv_stream import load_config  # noqa: E402

ROOT = L.ROOT


def scan_source(path: str) -> Dict:
    """Find grad-blocking constructs and report the enclosing function."""
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src)
    func_ranges = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_ranges.append((node.lineno, max(getattr(node, "end_lineno", node.lineno), node.lineno),
                                node.name))
    func_ranges.sort()

    def enclosing(lineno: int) -> str:
        best = "<module>"
        for lo, hi, name in func_ranges:
            if lo <= lineno <= hi:
                best = name
        return best

    patterns = {
        "detach": ".detach(",
        "no_grad": "no_grad()",
        "inference_mode": "inference_mode()",
        "requires_grad_false": "requires_grad_(False)",
        "requires_grad_eq_false": "requires_grad = False",
    }
    hits: List[dict] = []
    for label, pat in patterns.items():
        start = 0
        while True:
            i = src.find(pat, start)
            if i < 0:
                break
            lineno = src.count("\n", 0, i) + 1
            hits.append(dict(kind=label, line=lineno, function=enclosing(lineno)))
            start = i + len(pat)
    return dict(path=os.path.relpath(path, ROOT), hits=hits)


def group_of(name: str) -> str:
    if name.startswith("encoder.encoders0"):
        return "encoder.encoders0_front"
    if name.startswith("encoder.encoders."):
        return "encoder.encoders_%s" % ("first5" if int(name.split(".")[2]) < 5 else
                                        ("last5" if int(name.split(".")[2]) >= 45 else "middle"))
    if name.startswith("encoder.tp_encoders."):
        return "encoder.tp_encoders"
    if name.startswith("encoder.after_norm"):
        return "encoder.after_norm"
    if name.startswith("encoder.tp_norm"):
        return "encoder.tp_norm"
    if name.startswith("encoder."):
        return "encoder.other"
    if name.startswith("ctc."):
        return "ctc.ctc_lo"
    if name.startswith("embed"):
        return "embed_task_queries"
    return "other"


def pick_probe_params(sv) -> Dict[str, str]:
    """One representative parameter name per block for the update-delta test."""
    out: Dict[str, str] = {}
    names = [n for n, _ in sv.named_parameters()]
    enc0 = [n for n in names if n.startswith("encoder.encoders0") and n.endswith("weight")]
    back = [n for n in names if n.startswith("encoder.encoders.") and n.endswith("weight")]
    tp = [n for n in names if n.startswith("encoder.tp_encoders.") and n.endswith("weight")]
    ctc = [n for n in names if n.startswith("ctc.") and n.endswith("weight")]
    if enc0:
        out["front_encoders0"] = enc0[0]
    if back:
        idx = max(int(n.split(".")[2]) for n in back)
        cand = [n for n in back if int(n.split(".")[2]) == idx]
        out["back_encoder"] = cand[-1]
    if tp:
        out["tp_encoder"] = tp[-1]
    if ctc:
        out["ctc_out"] = ctc[-1]
    return out


def run_audit(cfg: Dict, device: torch.device, tier: int = 11,
              n_utts: int = 4, lr: float = 1e-4, seed: int = 0) -> Dict:
    report: Dict = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"),
                        device=str(device), tier_frames=tier, n_utts=n_utts)
    L.set_seed(seed)
    sv = L.build_stream_model(cfg["model_dir"], device="cpu", verbose=False,
                                pos_offset=cfg.get("model", {}).get("pos_offset", 4))
    sv.model.to(device)
    sv.model.train()

    # ---- 1. inventory ---------------------------------------------------
    groups = L.param_groups_report(sv)
    report["params_total"] = sum(p.numel() for p in sv.parameters())
    report["params_trainable"] = sum(p.numel() for p in sv.parameters() if p.requires_grad)
    report["groups"] = groups
    report["frozen"] = [n for n, p in sv.named_parameters() if not p.requires_grad]
    report["requires_grad_flags"] = sorted(set(bool(p.requires_grad) for p in sv.parameters()))
    report["n_param_tensors"] = sum(1 for _ in sv.parameters())

    # ---- 1b. layer layout (shared/COMMON_RULES.md #3: 70 encoder layers) --
    enc = sv.model.encoder
    n_main = len(enc.encoders0) + len(enc.encoders)
    n_tp = len(enc.tp_encoders)
    report["layer_layout"] = dict(
        encoders0=len(enc.encoders0),
        encoders=len(enc.encoders),
        tp_encoders=n_tp,
        main_layers=n_main,
        total_encoder_layers=n_main + n_tp,
        after_norm=bool(hasattr(enc, "after_norm")),
        tp_norm=bool(hasattr(enc, "tp_norm")),
        ctc_lo_shape=list(sv.model.ctc.ctc_lo.weight.shape),
        task_embed_removed=not hasattr(sv.model, "embed"),
        pos_offset=sv.pos_offset,
        layout_ok=bool(n_main == 50 and n_tp == 20 and n_main + n_tp == 70
                       and hasattr(enc, "after_norm") and hasattr(enc, "tp_norm")),
    )

    # ---- 2. optimizer coverage -----------------------------------------
    trainable = [p for p in sv.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.98), weight_decay=0.0)
    opt_ptrs = {id(p) for g in optimizer.param_groups for p in g["params"]}
    missing = [n for n, p in sv.named_parameters() if p.requires_grad and id(p) not in opt_ptrs]
    report["optimizer"] = dict(
        n_groups=len(optimizer.param_groups),
        n_params_covered=sum(p.numel() for g in optimizer.param_groups for p in g["params"]),
        missing_trainable=[n for n, p in sv.named_parameters() if p.requires_grad and id(p) not in opt_ptrs],
        coverage_ok=len(missing) == 0,
    )

    # ---- 3. static graph scan ------------------------------------------
    scan = scan_source(os.path.join(ROOT, "model", "streaming_sensevoice.py"))
    training_path_funcs = {"forward_reference", "_build_reference_ctx", "_layer_reference",
                           "_attn_reference", "_fsmn_reference", "_build_conv_windows",
                           "_add_positions", "_blocks_to_bounds"}
    scan["inside_training_forward"] = [h for h in scan["hits"] if h["function"] in training_path_funcs]
    scan["outside_training_forward"] = [h for h in scan["hits"] if h["function"] not in training_path_funcs]
    report["source_scan"] = scan

    # ---- 4. one real forward/backward ----------------------------------
    tokenizer = L.SpTokenizer(
        os.path.join(cfg["model_dir"], "chn_jpn_yue_eng_ko_spectok.bpe.model"),
        os.path.join(cfg["model_dir"], "tokens.json"))
    frontend = L.StreamingFrontend(os.path.join(cfg["model_dir"], "am.mvn"),
                                   dither=cfg["data"]["dither"])
    items = L.load_items("dev-clean", cfg["data"]["json_dir"], cfg["data"].get("source", "auto"))
    ds = L.LibriSpeechStreamDataset(items, tokenizer, frontend, [tier], seed=seed,
                                    min_frames=cfg["data"]["min_frames"],
                                    max_frames=cfg["data"]["max_frames"], fixed_tier=tier)
    loader = DataLoader(ds, batch_size=n_utts, shuffle=False, collate_fn=L.collate_stream)
    batch = next(iter(loader))
    before = {n: p.detach().clone() for n, p in sv.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    out = sv.forward_reference(batch["feats"].to(device), batch["feat_lens"].to(device),
                               batch["block_lens"].to(device), batch["tier_frames"].to(device),
                               with_ctc=True)
    loss, loss_sum = L.ctc_objective(sv, out.ctc_logits, out.out_lens,
                                     batch["targets"].to(device),
                                     batch["target_lens"].to(device))
    report["frontend_backend"] = frontend.backend
    report["forward"] = dict(
        loss=float(loss.item()), loss_sum=float(loss_sum.item()),
        loss_requires_grad=bool(loss.requires_grad),
        ctc_logits_shape=list(out.ctc_logits.shape),
        hidden_shape=list(out.hidden.shape),
        out_lens=batch["feat_lens"].tolist(),
        block_lens=[b[:int((b > 0).sum())].tolist() for b in batch["block_lens"]],
        feat_lens_len_ok=bool((batch["block_lens"].sum(1) == batch["feat_lens"]).all()),
    )
    loss.backward()

    # ---- 5. gradient presence / finiteness per block --------------------
    grad_groups: Dict[str, dict] = {}
    no_grad: List[str] = []
    nonfinite: List[str] = []
    for n, p in sv.named_parameters():
        if p.grad is None:
            no_grad.append(n)
            continue
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            nonfinite.append(n)
        key = group_of(n)
        e = grad_groups.setdefault(key, dict(tensors=0, numel=0, norm_sq=0.0, absmax=0.0, nonzero=0))
        e["tensors"] += 1
        e["numel"] += g.numel()
        e["norm_sq"] += float(g.double().pow(2).sum().item())
        e["absmax"] = max(e["absmax"], float(g.abs().max().item()))
        e["nonzero"] += int((g != 0).sum().item())
    for k, e in grad_groups.items():
        e["grad_norm"] = e.pop("norm_sq") ** 0.5
        e["nonzero_frac"] = e["nonzero"] / max(1, e["numel"])
    report["gradients"] = dict(
        groups=grad_groups,
        params_without_grad=no_grad,
        n_params_without_grad=len(no_grad),
        nonfinite=nonfinite,
        all_params_have_grad=len(no_grad) == 0,
    )

    # ---- 6. one real optimiser step ------------------------------------
    probes = pick_probe_params(sv)
    torch.nn.utils.clip_grad_norm_(trainable, 5.0)
    grad_norm_total = math.sqrt(sum(float(p.grad.double().pow(2).sum())
                                    for p in trainable if p.grad is not None))
    optimizer.step()
    deltas = {}
    for tag, name in probes.items():
        p = dict(sv.named_parameters())[name]
        d = (p.detach() - before[name]).abs()
        denom = before[name].abs().mean().item() + 1e-12
        deltas[tag] = dict(name=name, delta_max=float(d.max().item()),
                           delta_mean=float(d.mean().item()),
                           rel_delta_max=float(d.max().item() / denom),
                           changed=bool(float(d.max().item()) > 0.0))
    report["update"] = dict(grad_norm_total=grad_norm_total, probes=deltas,
                            all_probes_changed=all(v["changed"] for v in deltas.values()))
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tier", type=int, default=11)
    ap.add_argument("--n-utts", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rep = run_audit(cfg, device, tier=args.tier, n_utts=args.n_utts)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "audit", "param_grad_audit.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: rep[k] for k in
                      ("params_total", "params_trainable", "frozen", "optimizer",
                       "gradients", "update")}, indent=2, ensure_ascii=False)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



