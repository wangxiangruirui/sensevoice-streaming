#!/usr/bin/env python3
"""Training-side smoke checks for v2 configurations and initialization contract.

Static mode is dependency-free and checks all four groups before a scheduler job.
The optional run mode invokes the real trainer for two updates on a tiny subset.
"""
from __future__ import annotations
import argparse, json, os, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED = {
    "g1.yaml": ("causal", 2),
    "g2.yaml": ("block_bidirectional", 2),
    "g3.yaml": ("block_bidirectional", 3),
    "g4.yaml": ("block_bidirectional", 4),
}

def parse_simple_yaml(path):
    # The scheduler image has PyYAML. Keep static validation usable on login nodes.
    try:
        import yaml
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        text = pathlib.Path(path).read_text()
        def value(key):
            for line in text.splitlines():
                if line.strip().startswith(key + ":"):
                    return line.split(":", 1)[1].strip().strip('"\'')
            return None
        return {"run_name": value("run_name"), "model": {
            "attention_mode": value("attention_mode"),
            "history_multiplier": int(value("history_multiplier")),
        }, "init_weights": value("init_weights")}

def check_static():
    rows = []
    for name, (mode, hist) in EXPECTED.items():
        path = ROOT / "train" / "configs" / name
        if not path.exists():
            raise AssertionError("missing config " + str(path))
        cfg = parse_simple_yaml(path)
        got = (cfg.get("model", {}).get("attention_mode"),
               int(cfg.get("model", {}).get("history_multiplier")))
        if got != (mode, hist):
            raise AssertionError(f"{name}: got model={got}, expected={(mode, hist)}")
        init = cfg.get("init_weights")
        if not init or not str(init).endswith("best.pt"):
            raise AssertionError(f"{name}: init_weights must point to v1 best.pt")
        rows.append({"config": str(path), "run_name": cfg.get("run_name"),
                     "attention_mode": mode, "history_multiplier": hist,
                     "init_weights": init})
    print(json.dumps({"status": "PASS", "groups": rows}, indent=2))
    return rows

def run_tiny(config, init_weights, out_dir):
    cmd = [sys.executable, str(ROOT / "train" / "train_sv_stream.py"),
           "--config", str(ROOT / "train" / "configs" / config),
           "--init-weights", init_weights, "--out-dir", out_dir,
           "--run-name", "smoke_weight_only", "--epochs", "1",
           "--max-steps", "2", "--limit-train-utts", "8",
           "--limit-val-utts", "2", "--val-tiers", "5",
           "--save-every-steps", "0", "--log-every-steps", "1"]
    print("running", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="run two real updates")
    ap.add_argument("--config", default="g2.yaml")
    ap.add_argument("--init-weights", default="/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/train/runs/full_v1/best.pt")
    ap.add_argument("--out-dir", default=str(ROOT / "train" / "runs"))
    args = ap.parse_args()
    check_static()
    if args.run:
        raise SystemExit(run_tiny(args.config, args.init_weights, args.out_dir))
