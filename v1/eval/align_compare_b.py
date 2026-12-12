"""D's independent per-block reading for a B alignment file (A's protocol files
are still missing), plus a comparison table and an optional d_verify.json.

The block plan is taken from the audio itself: 660 ms blocks = 10560 samples,
last block = remainder, so the frame split is exactly what B used (11 frames per
full block, remainder for the tail).

Usage:
  python align_compare_b.py --b-json shared/align/b_model_1089.json \
      --write-d-verify shared/align/d_verify.json --leak
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"
sys.path.insert(0, os.path.join(ROOT, "eval", "src"))
sys.path.insert(0, os.path.join(ROOT, "eval"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from model import SenseVoiceSmall  # noqa: E402
from funasr.utils.load_utils import load_audio_text_image_video  # noqa: E402
from lib.stream import StreamingSenseVoice  # noqa: E402

DEV = "cuda:0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-json", required=True)
    ap.add_argument("--write-d-verify", default=None)
    ap.add_argument("--leak", action="store_true")
    ap.add_argument("--head-tail", type=int, default=3)
    ap.add_argument("--pos-offset", type=int, default=None)
    args = ap.parse_args()

    b = json.load(open(args.b_json, encoding="utf-8"))
    audio = b["audio"]
    tier_ms = int(b["tier_ms"])
    tier_frames = int(b["tier_frames"])
    pos_offset = int(b["pos_offset"] if args.pos_offset is None else args.pos_offset)

    model, kwargs = SenseVoiceSmall.from_pretrained(
        model=os.path.join(ROOT, "models", "SenseVoiceSmall"), device=DEV, disable_update=True)
    model.eval()
    frontend, tokenizer = kwargs["frontend"], kwargs["tokenizer"]
    frontend.dither = 0.0

    wav = load_audio_text_image_video([audio], fs=16000, audio_fs=16000,
                                      data_type="sound")[0].reshape(-1).float().cpu().numpy()
    block_samples = tier_ms * 16
    print(f"[data] {audio} samples={len(wav)} frames={b['total_feat_frames']} "
          f"B_end_sample_last={b['blocks'][-1]['end_sample']}")

    def run_blocks(wave, n_blocks=None):
        st = StreamingSenseVoice(model, frontend, tokenizer, device=DEV,
                                 block_frames=tier_frames, win_frames=2 * tier_frames,
                                 dither=0.0, pos_offset=pos_offset)
        rows = []
        pos = 0
        bi = 0
        while pos < len(wave) and (n_blocks is None or bi < n_blocks):
            e = min(pos + block_samples, len(wave))
            out = st.push(wave[pos:e], tier_ms, is_final=(e == len(wave)) or
                          (n_blocks is not None and bi == n_blocks - 1))
            if out["valid_len"]:
                h = out["hidden"][0].detach().double()
                am = out["ctc"][0].argmax(-1).tolist()
                rows.append({
                    "block_index": bi,
                    "start_sample": pos,
                    "end_sample": e,
                    "n_new_samples": e - pos,
                    "n_in_frames": int(out["valid_len"]),
                    "cum_feat_frames": int(st.n_frames),
                    "hidden_shape": list(out["hidden"].shape[1:]),
                    "ctc_shape": list(out["ctc"].shape[1:]),
                    "valid_len": int(out["valid_len"]),
                    "hidden_sum": float(h.sum().item()),
                    "ctc_argmax_head": am[: args.head_tail],
                    "ctc_argmax_tail": am[-args.head_tail:] if am else [],
                    "_hidden": out["hidden"].detach().cpu(),
                    "_ctc": out["ctc"].detach().cpu(),
                })
            pos = e
            bi += 1
        return rows

    rows = run_blocks(wav)
    print(f"[run] D produced {len(rows)} blocks, total frames={sum(r['valid_len'] for r in rows)}")
    print("\n blk | D.frames | B.frames | D.hidden_sum         | B.hidden_sum         | rel_err   | head_eq")
    worst = 0.0
    for d, bb in zip(rows, b["blocks"]):
        rel = abs(d["hidden_sum"] - bb["hidden_sum"]) / max(abs(bb["hidden_sum"]), 1e-9)
        worst = max(worst, rel)
        print(f" {d['block_index']:3d} | {d['valid_len']:8d} | {bb['valid_len']:8d} | "
              f"{d['hidden_sum']:20.6f} | {bb['hidden_sum']:20.6f} | {rel:.2e} | "
              f"{d['ctc_argmax_head'] == bb['ctc_argmax_head']}")
    print(f"\n[compare] worst hidden_sum rel_err vs B = {worst:.3e}")

    leak = None
    if args.leak:
        k = max(1, len(rows) - 1)
        cut = rows[k]["start_sample"]
        rng = np.random.RandomState(7)
        wav_b = wav.copy()
        wav_b[cut:] = (rng.randn(len(wav) - cut) * 0.05).astype(np.float32)
        rows_b = run_blocks(wav_b, n_blocks=k)
        max_dh = 0.0
        max_dc = 0.0
        for ra, rb in zip(rows[:k], rows_b):
            max_dh = max(max_dh, float((ra["_hidden"] - rb["_hidden"]).abs().max()))
            max_dc = max(max_dc, float((ra["_ctc"] - rb["_ctc"]).abs().max()))
        leak = {
            "k": k,
            "cut_sample": int(cut),
            "blocks_compared": k,
            "frames_compared": int(sum(r["valid_len"] for r in rows[:k])),
            "max_abs_diff_hidden": max_dh,
            "max_abs_diff_ctc": max_dc,
            "bitwise_identical": bool(max_dh == 0.0 and max_dc == 0.0),
            "note": "prefix kept, block k+1 onwards replaced by random noise",
        }
        print("[leak]", json.dumps(leak))

    if args.write_d_verify:
        doc = {
            "authority": "D",
            "generated_by": "eval/align_compare_b.py",
            "provisional": True,
            "recording_id": b["recording_id"],
            "audio": audio,
            "block_ms": tier_ms,
            "pos_offset": pos_offset,
            "win_frames": 2 * tier_frames,
            "model_dir": os.path.join(ROOT, "models", "SenseVoiceSmall"),
            "dither": 0.0,
            "notes": [
                "A 的 shared/align/recording.json / block_plan.json 尚未出现，"
                "本文件的音频与块计划取自 B 的 b_model 文件，块边界按真实音频长度重新计算"
                f"（最后一块真实 end_sample={rows[-1]['end_sample']}，"
                f"B 文件里是 {b['blocks'][-1]['end_sample']}）",
                "hidden_sum 为该块 hidden 的 float64 逐元素和",
                "ctc_argmax_head/tail 各取 3 个 token，与 B 一致",
            ],
            "total_feat_frames": int(sum(r["valid_len"] for r in rows)),
            "blocks": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
            "compare_with_b": {
                "file": os.path.basename(args.b_json),
                "hidden_sum_rel_err_max": worst,
                "valid_len_all_equal": all(d["valid_len"] == bb["valid_len"]
                                           for d, bb in zip(rows, b["blocks"])),
                "head_all_equal": all(d["ctc_argmax_head"] == bb["ctc_argmax_head"]
                                      for d, bb in zip(rows, b["blocks"])),
            },
            "future_leak_test": leak,
        }
        with open(args.write_d_verify, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=2)
        print("[done] wrote", args.write_d_verify)


if __name__ == "__main__":
    main()
