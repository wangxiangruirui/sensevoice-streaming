#!/usr/bin/env python3
"""Self-check for model/infer_stream.py on the three shared samples.

For each ``shared/samples/<name>`` (300 / 660 / 960 ms):
  * run the real CLI as a subprocess (``infer_stream.py --audio ... --ckpt ...``);
  * cross-check the block plan and per-block frame counts against A's
    ``block_plan.json`` / ``index.json``;
  * compute the *reference* transcript with D's independent masked full-context
    forward (``eval/lib/ref_full.forward_full_causal``), the whole-sentence
    frontend (dither=0) and the same CTC greedy decode, then compare token ids
    and normalised text token-for-token;
  * look for a same-sentence row in D's ``eval/out/*.jsonl`` and use it if found.

Also runs a sentence-internal tier-switch smoke (300,960,660) and compares the
per-block online result with ``forward_reference(tier_per_block=...)``.

Writes ``model/infer_stream_selfcheck.json`` and prints a summary.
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
from lib.ref_full import forward_full_causal  # noqa: E402
import svstream.features as Feat  # noqa: E402

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
SAMPLES = os.path.join(ROOT, "shared", "samples")
CKPT = os.path.join(ROOT, "train", "runs", "pilot1g_5k_lr1e4", "best.pt")
MODEL_DIR = os.path.join(ROOT, "models", "SenseVoiceSmall")
OUT_DIR = os.path.join(HERE, "infer_stream_selfcheck")
os.makedirs(OUT_DIR, exist_ok=True)


def run_cli(audio: str, block_ms: int, out: str, tier_switch: str | None = None,
            ckpt: str | None = CKPT) -> dict:
    cmd = [
        sys.executable,
        os.path.join(HERE, "infer_stream.py"),
        "--audio", audio,
        "--block-ms", str(block_ms),
        "--out", out,
        "--quiet",
    ]
    if ckpt:
        cmd += ["--ckpt", ckpt]
    if tier_switch:
        cmd += ["--tier-switch", tier_switch]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed ({proc.returncode}): {proc.stderr[-2000:]}")
    with open(out, "r", encoding="utf-8") as fh:
        res = json.load(fh)
    res["_wall_s"] = round(time.time() - t0, 2)
    res["_cmd"] = " ".join(cmd)
    return res


def d_reference_decode(sv, sp, audio: str, block_ms: int) -> dict:
    """D's independent masked full-context forward on the whole-sentence features."""
    wav, sr = IS.read_audio(audio)
    feats, flen = Feat.whole_sentence_features(wav, dither=0.0)
    c = block_ms // 60
    with torch.no_grad():
        hid = forward_full_causal(
            sv.model.encoder, feats, c, 2 * c, device=DEVICE, pos_offset=4
        )
        lp = sv.model.ctc.log_softmax(hid)
    y = lp[0].argmax(-1)
    y = torch.unique_consecutive(y, dim=-1)
    ids = [int(x) for x in y[y != 0].tolist()]
    text = sp.decode(ids) if ids else ""
    return dict(token_ids=ids, transcript=text, n_frames=int(feats.shape[0]))


def find_d_eval_rows(recording_id: str) -> list[dict]:
    """Look for same-sentence rows in D's eval/out/*.jsonl (may be absent)."""
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "eval", "out", "*.jsonl"))):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if recording_id not in line:
                        continue
                    obj = json.loads(line)
                    key = obj.get("key") or obj.get("utterance_id") or obj.get("recording_id")
                    if key == recording_id:
                        rows.append(dict(file=os.path.basename(path), row=obj))
        except Exception:
            continue
    return rows


def compare_norm(a: str, b: str) -> bool:
    return IS.normalize_text(a) == IS.normalize_text(b)


def main() -> int:
    print(f"[selfcheck] device={DEVICE} ckpt={CKPT}", flush=True)
    with open(os.path.join(SAMPLES, "index.json"), "r", encoding="utf-8") as fh:
        index = json.load(fh)
    samples = index["samples"]
    print(f"[selfcheck] {len(samples)} samples", flush=True)

    # one model instance for reference forwards (same weights as the CLI)
    t0 = time.time()
    sv, model_info = IS.load_model(MODEL_DIR, DEVICE, CKPT, verbose=False)
    sp, _ = IS.load_tokenizer(MODEL_DIR)
    print(f"[selfcheck] reference model loaded in {time.time()-t0:.1f}s", flush=True)

    report = dict(
        checkpoint=CKPT,
        model=model_info,
        device=DEVICE,
        generated=time.strftime("%Y-%m-%d %H:%M:%S"),
        samples=[],
    )

    for s in samples:
        name = s["name"]
        block_ms = int(s["block_ms"])
        audio = s["audio_path"]
        out_json = os.path.join(OUT_DIR, name + ".stream.json")
        print(f"[selfcheck] {name}: CLI block={block_ms}ms", flush=True)
        res = run_cli(audio, block_ms, out_json)
        print(
            f"[selfcheck] {name}: {res['n_blocks']} blocks, {res['total_feat_frames']} frames, "
            f"stream={res['timing']['stream_s']}s RTF={res['timing']['rtf']}",
            flush=True,
        )

        # ---- plan / frame-count cross-check against A's saved sample files ----
        with open(os.path.join(s["dir"], "block_plan.json"), "r", encoding="utf-8") as fh:
            bp = json.load(fh)
        saved = bp["blocks"]
        plan_ok = len(saved) == res["n_blocks"]
        frame_ok = len(saved) == res["n_blocks"]
        for i, (a, b) in enumerate(zip(saved, res["per_block"])):
            if int(a["start_sample"]) != b["start_sample"] or int(a["end_sample"]) != b["end_sample"]:
                plan_ok = False
            if a.get("n_feat_frames") is not None and int(a["n_feat_frames"]) != b["n_in_frames"]:
                frame_ok = False
        index_frames = s.get("per_block_n_feat_frames")
        index_frames_ok = (
            index_frames is not None
            and [int(x) for x in index_frames] == [int(b["n_in_frames"]) for b in res["per_block"]]
        )

        # ---- D's reference decode (masked full-context) ----
        dref = d_reference_decode(sv, sp, audio, block_ms)
        tok_match = [int(x) for x in res["token_ids"]] == dref["token_ids"]
        raw_match = res["transcript"] == dref["transcript"]
        norm_match = compare_norm(res["transcript"], dref["transcript"])

        # ---- D's eval/out rows, if the sentence exists there ----
        drows = find_d_eval_rows(s["recording_id"])
        dout_match = None
        if drows:
            row = drows[0]["row"]
            hyp = row.get("hyp_raw") or row.get("hyp") or row.get("text") or ""
            dout_match = compare_norm(res["transcript"], hyp)

        entry = dict(
            name=name,
            recording_id=s["recording_id"],
            block_ms=block_ms,
            n_blocks=res["n_blocks"],
            total_feat_frames=res["total_feat_frames"],
            transcript=res["transcript"],
            transcript_normalized=res["transcript_normalized"],
            token_count=len(res["token_ids"]),
            token_ids=res["token_ids"],
            rtf=res["timing"]["rtf"],
            stream_s=res["timing"]["stream_s"],
            load_s=res["timing"]["load_s"],
            block_forward_ms_mean=res["timing"]["block_forward_ms_mean"],
            per_block_frames=[b["n_in_frames"] for b in res["per_block"]],
            per_block_commit_ms=[b["commit_ms"] for b in res["per_block"]],
            plan_matches_saved_block_plan=bool(plan_ok),
            frames_match_saved_block_plan=bool(frame_ok),
            frames_match_index=bool(index_frames_ok),
            d_reference=dref,
            d_reference_token_match=bool(tok_match),
            d_reference_transcript_match=bool(raw_match),
            d_reference_normalized_match=bool(norm_match),
            d_eval_out_rows=[r["file"] for r in drows],
            d_eval_out_normalized_match=dout_match,
            cli_cmd=res["_cmd"],
            wall_s=res["_wall_s"],
        )
        report["samples"].append(entry)
        print(
            f"[selfcheck] {name}: token_match={tok_match} raw_match={raw_match} "
            f"norm_match={norm_match} plan_ok={plan_ok} frames_ok={frame_ok}",
            flush=True,
        )

    # ---------------------------------------------------------- tier switch smoke
    sw = dict(enabled=True)
    try:
        s = next(x for x in samples if x["block_ms"] == 660)
        out_json = os.path.join(OUT_DIR, s["name"] + ".tierswitch.json")
        res = run_cli(s["audio_path"], 660, out_json, tier_switch="300,960,660")
        tiers = [b["block_ms"] for b in res["per_block"]]
        lens = [b["n_in_frames"] for b in res["per_block"]]
        wav, _ = IS.read_audio(s["audio_path"])
        feats, flen = Feat.whole_sentence_features(wav, dither=0.0)
        bl = torch.tensor([lens], device=DEVICE)
        tf = torch.tensor([max(t // 60 for t in tiers)], device=DEVICE)
        tpb = torch.tensor([[t // 60 for t in tiers]], device=DEVICE)
        with torch.no_grad():
            ref = sv.forward_reference(
                torch.from_numpy(feats).float().to(DEVICE)[None],
                torch.tensor([feats.shape[0]], device=DEVICE),
                bl,
                tf,
                tier_per_block=tpb,
            )
        y = ref.ctc_logits[0].argmax(-1)
        y = torch.unique_consecutive(y, dim=-1)
        ref_ids = [int(x) for x in y[y != 0].tolist()]
        sw.update(
            sample=s["name"],
            tiers=tiers,
            frames=lens,
            total_frames=res["total_feat_frames"],
            stream_tokens=res["token_ids"],
            reference_tokens=ref_ids,
            token_match=[int(x) for x in res["token_ids"]] == ref_ids,
            transcript=res["transcript"],
            rtf=res["timing"]["rtf"],
        )
    except Exception as exc:  # noqa: BLE001
        sw.update(token_match=False, error=repr(exc))
    report["tier_switch_smoke"] = sw

    # ------------------------------------------------- D eval/out spot check
    spot = dict(enabled=True, rows=[])
    try:
        rows = []
        with open(os.path.join(ROOT, "eval", "out", "check_pilot_dev-clean.jsonl"),
                  "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
        for row in rows[:2]:
            key = row["key"]
            cand = glob.glob(
                os.path.join(ROOT, "..", "datasets", "librispeech", "LibriSpeech",
                             "dev-clean", "*", "*", key + ".flac")
            )
            if not cand:
                # fall back to the absolute LibriSpeech root
                cand = glob.glob(
                    "/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/"
                    "LibriSpeech/dev-clean/*/*/" + key + ".flac"
                )
            if not cand:
                spot["rows"].append(dict(key=key, error="audio not found"))
                continue
            out_json = os.path.join(OUT_DIR, "dout_" + key + ".stream.json")
            res = run_cli(cand[0], 660, out_json)
            raw_match = res["transcript"] == row.get("hyp_raw")
            norm_match = IS.normalize_text(res["transcript"]) == IS.normalize_text(
                row.get("hyp_raw", "")
            )
            spot["rows"].append(
                dict(
                    key=key,
                    cli_transcript=res["transcript"],
                    d_hyp_raw=row.get("hyp_raw"),
                    raw_match=bool(raw_match),
                    normalized_match=bool(norm_match),
                )
            )
        spot["all_match"] = all(r.get("raw_match") for r in spot["rows"]) and bool(spot["rows"])
    except Exception as exc:  # noqa: BLE001
        spot["error"] = repr(exc)
        spot["all_match"] = False
    report["d_eval_out_spotcheck"] = spot
    print(
        f"[selfcheck] D eval/out spot-check: "
        f"{[ (r.get('key'), r.get('raw_match')) for r in spot.get('rows', []) ]}",
        flush=True,
    )

    # ---------------------------------------------------------------- verdict
    ok = all(
        x["d_reference_token_match"]
        and x["d_reference_transcript_match"]
        and x["plan_matches_saved_block_plan"]
        and x["frames_match_saved_block_plan"]
        and x["frames_match_index"]
        for x in report["samples"]
    ) and bool(sw.get("token_match")) and bool(spot.get("all_match"))
    report["verdict"] = "PASS" if ok else "FAIL"

    out = os.path.join(HERE, "infer_stream_selfcheck.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"[selfcheck] verdict={report['verdict']} wrote {out}", flush=True)
    for x in report["samples"]:
        print(
            f"  {x['name']}: RTF={x['rtf']} blocks={x['n_blocks']} frames={x['total_feat_frames']} "
            f"tokens={x['token_count']} token_match={x['d_reference_token_match']} "
            f"text={x['transcript']!r}",
            flush=True,
        )
    print(f"  tier_switch: token_match={sw.get('token_match')} tiers={sw.get('tiers')}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
