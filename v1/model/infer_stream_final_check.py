#!/usr/bin/env python3
"""Final-weight verification for model/infer_stream.py.

1. Three test-clean sentences that D already evaluated with the final checkpoint
   (rows of eval/out/final660_test-clean.jsonl, which also carry ``tok_ids``):
   run the real CLI with ``--ckpt train/runs/full_v1/best.pt --block-ms 660`` and
   compare token-by-token with D's greedy tokens / transcript / frame counts.
2. RTF and per-block timing for each sentence on the final weights.
3. Sentence-internal tier-switch smoke (300,960,660) with the final weights:
   online cached result vs ``forward_reference(tier_per_block=...)``.

Writes model/infer_stream_final_check.json and (per-sentence) full JSON under
model/infer_stream_final/.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(ROOT, "data"), os.path.join(ROOT, "eval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import infer_stream as IS  # noqa: E402
import svstream.features as Feat  # noqa: E402

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
MODEL_DIR = os.path.join(ROOT, "models", "SenseVoiceSmall")
CKPT = os.path.join(ROOT, "train", "runs", "full_v1", "best.pt")
OUT_DIR = os.path.join(HERE, "infer_stream_final")
os.makedirs(OUT_DIR, exist_ok=True)
LS = "/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/LibriSpeech/test-clean"
D_JSONL = os.path.join(ROOT, "eval", "out", "final660_test-clean.jsonl")
KEYS = ["2094-142345-0041", "1089-134686-0021", "1995-1836-0004"]  # short / median / long


def audio_of(key: str) -> str:
    parts = key.split("-")
    p = os.path.join(LS, parts[0], parts[1], key + ".flac")
    if os.path.exists(p):
        return p
    cand = glob.glob(os.path.join(LS, "*", "*", key + ".flac"))
    if not cand:
        raise FileNotFoundError(key)
    return cand[0]


def run_cli(audio: str, block_ms: int, out: str, tier_switch: str | None = None) -> dict:
    cmd = [
        sys.executable, os.path.join(HERE, "infer_stream.py"),
        "--audio", audio, "--block-ms", str(block_ms),
        "--ckpt", CKPT, "--out", out, "--quiet",
    ]
    if tier_switch:
        cmd += ["--tier-switch", tier_switch]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed: {proc.stderr[-2000:]}")
    with open(out, "r", encoding="utf-8") as fh:
        res = json.load(fh)
    res["_cmd"] = " ".join(cmd)
    return res


def decode_ref_tokens(sv, feats: np.ndarray, block_lens: list[int], tier_per_block: list[int] | None):
    T = int(sum(block_lens))
    tf = max(tier_per_block) if tier_per_block else block_lens[0] // 1
    with torch.no_grad():
        if tier_per_block is None:
            # fixed plan: every block has the same tier
            tier = int(block_lens[0])
            out = sv.forward_reference(
                torch.from_numpy(feats).float().to(DEVICE)[None],
                torch.tensor([T], device=DEVICE),
                torch.tensor([block_lens], device=DEVICE),
                torch.tensor([tier], device=DEVICE),
            )
        else:
            out = sv.forward_reference(
                torch.from_numpy(feats).float().to(DEVICE)[None],
                torch.tensor([T], device=DEVICE),
                torch.tensor([block_lens], device=DEVICE),
                torch.tensor([tf], device=DEVICE),
                tier_per_block=torch.tensor([tier_per_block], device=DEVICE),
            )
    y = out.ctc_logits[0].argmax(-1)
    y = torch.unique_consecutive(y, dim=-1)
    return [int(x) for x in y[y != 0].tolist()]


def main() -> int:
    print(f"[final] ckpt={CKPT} device={DEVICE}", flush=True)
    rows = {}
    with open(D_JSONL, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            rows[r["key"]] = r
    report = dict(
        checkpoint=CKPT,
        checkpoint_size=os.path.getsize(CKPT),
        device=DEVICE,
        block_ms=660,
        generated=time.strftime("%Y-%m-%d %H:%M:%S"),
        sentences=[],
    )

    for key in KEYS:
        if key not in rows:
            raise KeyError(f"{key} not in {D_JSONL}")
        row = rows[key]
        audio = audio_of(key)
        out_json = os.path.join(OUT_DIR, key + ".stream.json")
        res = run_cli(audio, 660, out_json)
        our_ids = [int(x) for x in res["token_ids"]]
        d_ids = [int(x) for x in row["tok_ids"]]
        entry = dict(
            key=key,
            audio=audio,
            duration_s=res["duration_s"],
            n_samples=res["num_samples"],
            d_n_samples=row.get("n_samples"),
            n_blocks=res["n_blocks"],
            total_feat_frames=res["total_feat_frames"],
            d_n_frames=row.get("n_frames"),
            n_tokens=len(our_ids),
            d_n_tokens=len(d_ids),
            token_match=our_ids == d_ids,
            transcript_match=res["transcript"] == row.get("hyp_raw"),
            normalized_match=res["transcript_normalized"] == row.get("hyp"),
            transcript=res["transcript"],
            d_hyp_raw=row.get("hyp_raw"),
            rtf=res["timing"]["rtf"],
            stream_s=res["timing"]["stream_s"],
            load_s=res["timing"]["load_s"],
            block_forward_ms_mean=res["timing"]["block_forward_ms_mean"],
            block_total_ms_mean=res["timing"]["block_total_ms_mean"],
            per_block_frames=[b["n_in_frames"] for b in res["per_block"]],
            per_block_forward_ms=[b["forward_ms"] for b in res["per_block"]],
            checkpoint_missing=res["model"].get("checkpoint_missing"),
            checkpoint_unexpected=res["model"].get("checkpoint_unexpected"),
            cli_cmd=res["_cmd"],
        )
        report["sentences"].append(entry)
        print(
            f"[final] {key}: frames {res['total_feat_frames']} (D {row.get('n_frames')}) "
            f"tokens {len(our_ids)}/{len(d_ids)} match={entry['token_match']} "
            f"raw={entry['transcript_match']} RTF={entry['rtf']} stream={res['timing']['stream_s']}s",
            flush=True,
        )

    # ---------------------------------------------- tier-switch smoke (final weights)
    t0 = time.time()
    sv, model_info = IS.load_model(MODEL_DIR, DEVICE, CKPT, verbose=False)
    print(f"[final] reference model loaded in {time.time()-t0:.1f}s", flush=True)
    key = KEYS[1]
    audio = audio_of(key)
    out_json = os.path.join(OUT_DIR, key + ".tierswitch.json")
    res_sw = run_cli(audio, 660, out_json, tier_switch="300,960,660")
    tiers = [int(b["block_ms"]) for b in res_sw["per_block"]]
    lens = [int(b["n_in_frames"]) for b in res_sw["per_block"]]
    wav, _ = IS.read_audio(audio)
    feats, flen = Feat.whole_sentence_features(wav, dither=0.0)
    if int(flen) != int(res_sw["total_feat_frames"]):
        raise RuntimeError(f"reference feature frames {flen} != CLI {res_sw['total_feat_frames']}")
    ref_ids = decode_ref_tokens(sv, feats, lens, [t // 60 for t in tiers])
    sw = dict(
        key=key,
        tiers=tiers,
        frames=lens,
        total_frames=int(res_sw["total_feat_frames"]),
        total_valid_frames=int(res_sw["total_valid_frames"]),
        stream_tokens=[int(x) for x in res_sw["token_ids"]],
        reference_tokens=ref_ids,
        token_match=[int(x) for x in res_sw["token_ids"]] == ref_ids,
        transcript=res_sw["transcript"],
        rtf=res_sw["timing"]["rtf"],
        stream_s=res_sw["timing"]["stream_s"],
        block_forward_ms_mean=res_sw["timing"]["block_forward_ms_mean"],
        checkpoint_missing=res_sw["model"].get("checkpoint_missing"),
        checkpoint_unexpected=res_sw["model"].get("checkpoint_unexpected"),
    )
    report["tier_switch"] = sw
    print(
        f"[final] tier-switch tiers={tiers} frames={lens} token_match={sw['token_match']} "
        f"RTF={sw['rtf']}",
        flush=True,
    )

    ok = (
        all(
            s["token_match"] and s["transcript_match"] and s["normalized_match"]
            and s["total_feat_frames"] == s["d_n_frames"]
            and s["n_samples"] == s["d_n_samples"]
            and s["checkpoint_missing"] == ["embed.weight"]
            and s["checkpoint_unexpected"] == []
            for s in report["sentences"]
        )
        and sw["token_match"]
    )
    report["verdict"] = "PASS" if ok else "FAIL"
    report["model"] = model_info
    out = os.path.join(HERE, "infer_stream_final_check.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"[final] verdict={report['verdict']} wrote {out}", flush=True)
    for s in report["sentences"]:
        print(
            f"  {s['key']}: RTF={s['rtf']} stream={s['stream_s']}s blocks={s['n_blocks']} "
            f"tokens={s['n_tokens']} match={s['token_match']} text={s['transcript']!r}",
            flush=True,
        )
    print(f"  tier_switch: match={sw['token_match']} RTF={sw['rtf']}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
