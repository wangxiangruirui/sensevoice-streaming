"""Summarise a finished (or running) full-training run from train_log.jsonl.

Emits: per-epoch L1 curve, L2 checkpoints (epochs 4/8/12/end) with the six WER
cells, the best checkpoint by L2 mean WER, checkpoint paths and sizes, and a
ready-to-paste handoff block for Agent D.

    python train/summarize_full.py --run-name full_v1
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="full_v1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_dir = os.path.join(ROOT, "train", "runs", args.run_name)
    log_path = os.path.join(run_dir, "train_log.jsonl")
    rows = []
    with open(log_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    steps = [r for r in rows if r.get("event") == "step"]
    vals = [r for r in rows if r.get("event") == "val"]
    ckpts = [r for r in rows if r.get("event") == "ckpt"]
    end = [r for r in rows if r.get("event") == "train_end"]

    print(f"run={args.run_name}  steps_logged={len(steps)}  val_events={len(vals)}")
    if steps:
        print(f"last step: {steps[-1].get('step')}  loss={steps[-1].get('loss'):.4f} "
              f"gnorm={steps[-1].get('gnorm')}  peak_mem={steps[-1].get('peak_mem_gb')} GB")
    if end:
        print(f"train_end: {json.dumps(end[-1], ensure_ascii=False)}")

    print("\n== L1 curve (per epoch, 400 utts/subset x 3 tiers) ==")
    print(f"{'epoch':>5} {'step':>7} {'L1_mean':>8} " +
          " ".join(f"{k:>16}" for k in ("dev-clean@300", "dev-clean@660", "dev-clean@960",
                                        "dev-other@300", "dev-other@660", "dev-other@960")))
    l1_rows = []
    for r in vals:
        cells = r.get("l1_cells") or {}
        if not cells:
            continue

        def cell(name):
            v = cells.get(name) or {}
            return v.get("wer")

        keys = ["dev-clean@300ms", "dev-clean@660ms", "dev-clean@960ms",
                "dev-other@300ms", "dev-other@660ms", "dev-other@960ms"]
        line = f"{r.get('epoch'):>5} {r.get('step'):>7} {r.get('l1_metric'):>8.2f} " + \
               " ".join(f"{(cell(k) if cell(k) is not None else float('nan')):>16.2f}" for k in keys)
        print(line)
        l1_rows.append(dict(epoch=r.get("epoch"), step=r.get("step"),
                            mean=r.get("l1_metric"),
                            cells={k: cell(k) for k in keys}))

    print("\n== L2 (full dev) evaluations ==")
    l2_rows = []
    for r in vals:
        cells = r.get("l2_cells")
        if not cells:
            continue
        keys = ["dev-clean@300ms", "dev-clean@660ms", "dev-clean@960ms",
                "dev-other@300ms", "dev-other@660ms", "dev-other@960ms"]
        print(f"epoch {r.get('epoch')} step {r.get('step')} mean {r.get('l2_metric'):.3f}")
        for k in keys:
            c = cells.get(k, {})
            print(f"   {k:<20} WER={c.get('wer'):6.2f}%  utts={c.get('utts')} "
                  f"errors={c.get('errors')}/{c.get('ref_words')}")
        l2_rows.append(dict(epoch=r.get("epoch"), step=r.get("step"),
                            mean=r.get("l2_metric"),
                            cells={k: cells.get(k, {}).get("wer") for k in keys}))

    best = None
    if l2_rows:
        best = min(l2_rows, key=lambda x: x["mean"])
    print("\n== checkpoints ==")
    for f in sorted(os.listdir(run_dir)):
        if f.endswith(".pt"):
            p = os.path.join(run_dir, f)
            print(f"   {f:<24} {os.path.getsize(p)/2**30:6.2f} GB")
    if best:
        print(f"\nBEST by L2 mean WER: epoch {best['epoch']} step {best['step']} "
              f"mean {best['mean']:.3f}%  -> {os.path.join(run_dir, 'best.pt')}")
        for k, v in best["cells"].items():
            print(f"   {k:<20} {v:.2f}%")

    summary = dict(run=args.run_name, l1=l1_rows, l2=l2_rows, best=best,
                   checkpoint=os.path.join(run_dir, "best.pt"),
                   checkpoints=[f for f in sorted(os.listdir(run_dir)) if f.endswith(".pt")],
                   train_end=end[-1] if end else None)
    out = args.out or os.path.join(run_dir, "summary.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"\nsummary -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
