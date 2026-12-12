"""D's independent per-block verification -> shared/align/d_verify.json.

Reads A's shared/align/recording.json + block_plan.json, runs D's own block-cached
streaming forward (eval/lib/stream.py) on the real waveform, and writes the
protocol fields from D's own readings.

Frame-count convention (important): the frontend returns ceil(n_mel/6) LFR frames
for a prefix.  Only floor((N-880)/960)+1 of them are *complete* while audio is
still arriving; the last one is a flush frame that duplicates the last mel frame.
For the final block of an utterance that flush frame is legitimate and is
committed, so the declared total is the frontend count (A/B use the same).
Both numbers are reported per block and in the summary.

Usage:
  python verify_align.py --write-d-verify .../shared/align/d_verify.json --leak
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT_DEFAULT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--align-dir", default=None)
    ap.add_argument("--write-d-verify", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dither", type=float, default=0.0)
    ap.add_argument("--pos-offset", type=int, default=4)
    ap.add_argument("--head-tail", type=int, default=3)
    ap.add_argument("--leak", action="store_true")
    args = ap.parse_args()

    root = args.root
    align_dir = args.align_dir or os.path.join(root, "shared", "align")
    out_path = args.write_d_verify or os.path.join(align_dir, "d_verify.json")
    sys.path.insert(0, os.path.join(root, "eval", "src"))
    sys.path.insert(0, os.path.join(root, "eval"))

    import numpy as np
    import torch
    from model import SenseVoiceSmall
    from funasr.utils.load_utils import load_audio_text_image_video
    from lib.stream import StreamingSenseVoice, lfr_availability

    rec = json.load(open(os.path.join(align_dir, "recording.json"), encoding="utf-8"))
    plan = json.load(open(os.path.join(align_dir, "block_plan.json"), encoding="utf-8"))
    block_ms = int(plan["block_ms"])
    blocks = plan["blocks"]
    c_frames = block_ms // 60
    print(f"[align] recording={rec['recording_id']} block_ms={block_ms} n_blocks={len(blocks)}")

    model, kwargs = SenseVoiceSmall.from_pretrained(
        model=os.path.join(root, "models", "SenseVoiceSmall"), device=args.device,
        disable_update=True)
    model.eval()
    frontend, tokenizer = kwargs["frontend"], kwargs["tokenizer"]

    wav = load_audio_text_image_video([rec["audio_path"]], fs=16000, audio_fs=16000,
                                      data_type="sound")[0].reshape(-1).float().cpu().numpy()
    n = len(wav)
    n_mel = 1 + (n - 400) // 160
    n_lfr = -(-n_mel // 6)
    n_complete = lfr_availability(n)
    print(f"[data] samples={n} (recording.json says {rec['num_samples']}) "
          f"mel={n_mel} lfr={n_lfr} complete_lfr={n_complete} flush={n_lfr - n_complete}")

    def run(wave, final_block, max_blocks=None):
        st = StreamingSenseVoice(model, frontend, tokenizer, device=args.device,
                                 block_frames=c_frames, win_frames=2 * c_frames,
                                 dither=args.dither, pos_offset=args.pos_offset)
        rows = []
        pos = 0
        for bi in range(len(blocks)):
            if max_blocks is not None and bi >= max_blocks:
                break
            e = min(pos + int(blocks[bi]["n_new_samples"]), len(wave))
            if e <= pos:
                break
            is_final = (bi == final_block) or (e >= len(wave))
            out = st.push(wave[pos:e], block_ms, is_final=is_final)
            complete_avail = lfr_availability(e)
            rows.append({
                "block_index": bi,
                "start_sample": pos,
                "end_sample": e,
                "n_new_samples": e - pos,
                "n_in_frames": int(out["valid_len"]),
                "n_feat_frames_complete_only": int(max(0, complete_avail - st.n_frames
                                                       + out["valid_len"])),
                "cum_feat_frames": int(st.n_frames),
                "cum_complete_frames": int(complete_avail),
                "hidden_shape": list(out["hidden"].shape[1:]),
                "ctc_shape": list(out["ctc"].shape[1:]),
                "valid_len": int(out["valid_len"]),
                "hidden_sum": float(out["hidden"][0].detach().double().sum().item()),
                "ctc_argmax_head": out["ctc"][0].argmax(-1)[: args.head_tail].tolist(),
                "ctc_argmax_tail": out["ctc"][0].argmax(-1)[-args.head_tail:].tolist(),
                "_hidden": out["hidden"].detach().cpu() if out["valid_len"] else None,
                "_ctc": out["ctc"].detach().cpu() if out["valid_len"] else None,
            })
            pos = e
        return rows, st

    rows, st = run(wav, len(blocks) - 1)
    total_frames = sum(r["valid_len"] for r in rows)
    total_complete = sum(r["n_feat_frames_complete_only"] for r in rows)
    print(f"[run] D committed {total_frames} frames (complete-only count {total_complete})")

    # -------------------------------------------------- waveform-level leak test
    leak = None
    if args.leak:
        k = len(blocks) - 2          # keep blocks 0..k-1 (k blocks) as the prefix
        cut = int(blocks[k]["start_sample"])
        host = os.path.join(align_dir, "recording.json")
        rng = np.random.RandomState(20261125)
        suffix_noise = (rng.randn(n - cut) * 0.05).astype(np.float32)
        # a genuinely different speech suffix: another LibriSpeech utterance
        audio_root = rec.get("audio_root",
                             "/hpc_stor03/sjtu_home/xiangrui.wang/datasets/librispeech/LibriSpeech")
        other = os.path.join(audio_root, "dev-clean", "2035", "152373",
                             "2035-152373-0013.flac")
        alt = load_audio_text_image_video([other], fs=16000, audio_fs=16000,
                                          data_type="sound")[0].reshape(-1)
        alt = alt.float().cpu().numpy()
        while len(alt) < n - cut:
            alt = np.concatenate([alt, alt])
        suffix_speech = np.ascontiguousarray(alt[: n - cut])
        results = {}
        for name, suffix in (("noise", suffix_noise), ("other_utterance", suffix_speech)):
            wav_b = np.concatenate([wav[:cut], suffix])
            rows_b, _ = run(wav_b, k - 1, max_blocks=k)   # truncated: last block is k-1
            max_dh = max_dc = 0.0
            for ra, rb in zip(rows[:k], rows_b[:k]):
                if ra["_hidden"] is None:
                    continue
                max_dh = max(max_dh, float((ra["_hidden"] - rb["_hidden"]).abs().max()))
                max_dc = max(max_dc, float((ra["_ctc"] - rb["_ctc"]).abs().max()))
            results[name] = {
                "blocks_compared": k,
                "frames_compared": int(sum(r["valid_len"] for r in rows[:k])),
                "max_abs_diff_hidden": max_dh,
                "max_abs_diff_ctc": max_dc,
                "bitwise_identical": bool(max_dh == 0.0 and max_dc == 0.0),
            }
        leak = {
            "design": "prefix = first k blocks of the real waveform; the rest of the "
                      "waveform is replaced by (a) random noise and (b) another "
                      "LibriSpeech utterance, then both are run through D's block-cached "
                      "forward with the same block boundaries; committed blocks 0..k-1 "
                      "must be bitwise identical",
            "k_blocks_in_prefix": k,
            "cut_sample": cut,
            "runs": results,
            "all_bitwise_identical": all(r["bitwise_identical"] for r in results.values()),
        }
        print("[leak]", json.dumps(leak, indent=2))

    # ------------------------------------------------------- compare with A / B
    cmp = {}
    a_path = os.path.join(align_dir, "a_features.json")
    if os.path.exists(a_path):
        a = json.load(open(a_path, encoding="utf-8"))
        arows = a["blocks"]
        same_frames = [r["valid_len"] for r in rows] == [x["n_feat_frames"] for x in arows]
        same_cum = [r["cum_feat_frames"] for r in rows] == \
                   [x["cum_feat_frames"] for x in arows]
        cmp["A"] = {
            "file": "a_features.json",
            "A_sum_n_feat_frames": a.get("sum_n_feat_frames"),
            "D_sum_valid_len": total_frames,
            "per_block_equal": bool(same_frames),
            "cum_equal": bool(same_cum),
            "A_n_mel_frames_total": a.get("n_mel_frames_total"),
            "D_n_mel_frames_total": n_mel,
            "A_target_len": a.get("target_len"),
            "D_target_token_ids_len": len(a.get("target_token_ids", [])),
            "A_per_block_token_sum": sum(len(x) for x in a.get("target_token_ids_per_block", [])),
        }
        print("[A]", json.dumps(cmp["A"], indent=1))
    b_path = os.path.join(align_dir, "b_model.json")
    if os.path.exists(b_path):
        b = json.load(open(b_path, encoding="utf-8"))
        brows = b["blocks"] if isinstance(b, dict) else b
        rel = []
        for d_row, b_row in zip(rows, brows):
            rel.append(abs(d_row["hidden_sum"] - float(b_row["hidden_sum"])) /
                       max(abs(float(b_row["hidden_sum"])), 1e-9))
        cmp["B"] = {
            "file": "b_model.json",
            "n_blocks_compared": len(rel),
            "hidden_sum_rel_err_max": max(rel) if rel else None,
            "valid_len_equal": [r["valid_len"] for r in rows] ==
                               [x.get("valid_len") for x in brows[:len(rows)]],
        }
        print("[B]", json.dumps(cmp["B"], indent=1))

    doc = {
        "authority": "D",
        "generated_by": "eval/verify_align.py",
        "recording_id": rec["recording_id"],
        "audio": rec["audio_path"],
        "num_samples": n,
        "block_ms": block_ms,
        "win_frames": 2 * c_frames,
        "pos_offset": args.pos_offset,
        "dither": args.dither,
        "model_dir": os.path.join(root, "models", "SenseVoiceSmall"),
        "frame_count_note": {
            "n_mel_frames": int(n_mel),
            "n_lfr_frames_frontend": int(n_lfr),
            "n_complete_lfr_frames": int(n_complete),
            "flush_frames": int(n_lfr - n_complete),
            "declared_total_committed": int(total_frames),
            "sum_complete_only": int(total_complete),
            "explanation": (
                "第 16 块（尾块 330 ms）前端返回 6 帧 = 5 个完整帧 + 1 个句末 flush 帧"
                "（复制最后一个 mel 帧）。D 的 floor((N-880)/960)+1 公式在 N=163680 时"
                "给 170 个完整帧；按协议句末把 flush 帧一起提交，总数 171 与 A/B 一致。"),
        },
        "total_feat_frames": int(total_frames),
        "blocks": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        "future_leak_test": leak,
        "compare": cmp,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
    print("[done] wrote", out_path)

    print("\n blk | D.valid | cum | D.hidden_sum | A.n_feat | A.cum")
    for d, a_row in zip(rows, json.load(open(a_path, encoding="utf-8"))["blocks"]
                        if os.path.exists(a_path) else []):
        print(f" {d['block_index']:3d} | {d['valid_len']:7d} | {d['cum_feat_frames']:3d} | "
              f"{d['hidden_sum']:14.6f} | {a_row['n_feat_frames']:8d} | "
              f"{a_row['cum_feat_frames']:5d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
