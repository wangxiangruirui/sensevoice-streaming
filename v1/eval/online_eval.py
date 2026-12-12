"""Full incremental online evaluation: real block-by-block streaming.

Per tier (300/660/960 ms) and subset (test-clean/test-other):
  * A's ``svstream`` StreamingFeatureExtractor (dither=0, 60 ms LFR frames);
  * B's deployed ``forward_online`` with a per-utterance StreamState;
  * incremental greedy CTC decode that carries blank/repeat state across blocks;
  * per-block feature/forward timings and the audio-clock pipeline timeline
    (block arrival -> compute start -> compute finish -> backlog);
  * per-token (block_idx, frame_idx, commit audio ms, finish audio ms).

Output: one jsonl per (tier, subset) in eval/online_final/.

Usage:
  python online_eval.py --tier 660 --subsets test-clean,test-other \
      --ckpt .../best.pt --out-dir online_final
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"
MODEL_DIR = os.path.join(ROOT, "models", "SenseVoiceSmall")
DEV = "cuda:0"
BLANK = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, required=True)
    ap.add_argument("--subsets", default="test-clean,test-other")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="online_final")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=DEV)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(ROOT, "model"))
    sys.path.insert(0, os.path.join(ROOT, "data"))
    sys.path.insert(0, os.path.join(ROOT, "eval", "src"))

    import numpy as np
    import torch
    from streaming_sensevoice import load_streaming_sensevoice
    from svstream.features import StreamingFeatureExtractor
    from svstream import manifest as M
    from funasr.utils.load_utils import load_audio_text_image_video
    from lib import textnorm
    from lib.tokmap import token_pieces

    c_frames = args.tier // 60
    block_samples = args.tier * 16
    out_dir = os.path.join(ROOT, "eval", args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    sv = load_streaming_sensevoice(MODEL_DIR, device=args.device, pos_offset=4)
    ck = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    sd = ck.get("model", ck.get("state_dict", ck))
    clean = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = sv.load_state_dict(clean, strict=False)
    sv.eval()
    print(f"[init] {args.ckpt}: missing={len(missing)} {list(missing)[:3]} "
          f"unexpected={len(unexpected)} load_s={time.time()-t0:.1f}", flush=True)

    # tokenizer for decode / pieces
    tok_path = os.path.join(MODEL_DIR, "chn_jpn_yue_eng_ko_spectok.bpe.model")
    tokens_json = os.path.join(MODEL_DIR, "tokens.json")
    sys.path.insert(0, os.path.join(ROOT, "train"))
    from sv_stream_lib import SpTokenizer
    tokenizer = SpTokenizer(tok_path, tokens_json)

    fe = StreamingFeatureExtractor(dither=0.0)

    # ------------------------------------------------------------------ warmup
    warm = np.random.RandomState(0).randn(3 * block_samples).astype(np.float32) * 0.01
    st = fe.new_state()
    stt = sv.init_state(batch_size=1, tier_frames=c_frames, max_tier_frames=c_frames,
                        device=args.device)
    for i in range(3):
        seg = warm[i * block_samples:(i + 1) * block_samples]
        fl, n_out, st = fe.push(seg, i == 2, st)
        if n_out:
            ft = torch.from_numpy(fl).float().to(args.device)[None]
            sv.forward_online(ft, stt, is_final=(i == 2), with_ctc=True)
    torch.cuda.synchronize()
    print("[warmup] done", flush=True)

    summary = {"tier_ms": args.tier, "ckpt": args.ckpt, "subsets": {}}
    for subset in [s for s in args.subsets.split(",") if s]:
        items = M.load_split(subset)
        if args.limit:
            items = items[: args.limit]
        out_path = os.path.join(out_dir, f"online_{args.tier}_{subset}.jsonl")
        print(f"[{subset}] {len(items)} utts -> {out_path}", flush=True)
        t_sub = time.time()
        n_done = 0
        with open(out_path, "w", encoding="utf-8") as fh:
            for it in items:
                uid = it.utterance_id
                ref = it.transcript
                wav = load_audio_text_image_video([it.audio_path], fs=16000, audio_fs=16000,
                                                  data_type="sound")[0].reshape(-1)
                wav = wav.float().cpu().numpy()
                fstate = fe.new_state()
                sstate = sv.init_state(batch_size=1, tier_frames=c_frames,
                                       max_tier_frames=c_frames, device=args.device)
                blocks, tok_ids, tok_blocks, tok_frames, tok_commit, tok_finish = \
                    [], [], [], [], [], []
                prev = None          # previous argmax id (including blank) across blocks
                n_feat_total = 0
                prev_finish = 0.0
                pos = 0
                bi = 0
                while pos < len(wav):
                    e = min(pos + block_samples, len(wav))
                    is_final = e >= len(wav)
                    audio_end_ms = e / 16.0
                    tf0 = time.perf_counter()
                    fl, n_out, fstate = fe.push(wav[pos:e], is_final, fstate)
                    tf1 = time.perf_counter()
                    if n_out:
                        ft = torch.from_numpy(fl).float().to(args.device)[None]
                        out = sv.forward_online(ft, sstate, is_final=is_final, with_ctc=True)
                        torch.cuda.synchronize()
                    else:
                        out = None
                    tf2 = time.perf_counter()
                    feat_ms = (tf1 - tf0) * 1000.0
                    fwd_ms = (tf2 - tf1) * 1000.0
                    start_ms = max(audio_end_ms, prev_finish)
                    backlog_ms = max(0.0, prev_finish - audio_end_ms)
                    finish_ms = start_ms + feat_ms + fwd_ms
                    prev_finish = finish_ms
                    if out is not None and n_out:
                        ids = out.ctc_logits[0].argmax(-1).tolist()
                        for fi, tok in enumerate(ids):
                            if tok != BLANK and tok != prev:
                                tok_ids.append(int(tok))
                                tok_blocks.append(bi)
                                tok_frames.append(int(fi))
                                tok_commit.append(audio_end_ms)
                                tok_finish.append(finish_ms)
                            prev = tok
                        n_feat_total += n_out
                    blocks.append({
                        "i": bi, "start_sample": pos, "end_sample": e,
                        "audio_end_ms": round(audio_end_ms, 3),
                        "n_feat": int(n_out),
                        "feat_ms": round(feat_ms, 3), "fwd_ms": round(fwd_ms, 3),
                        "start_ms": round(start_ms, 3), "finish_ms": round(finish_ms, 3),
                        "backlog_ms": round(backlog_ms, 3),
                    })
                    pos = e
                    bi += 1
                hyp_raw = tokenizer.decode(tok_ids)
                rec = {
                    "utt_id": uid, "subset": subset, "tier_ms": args.tier,
                    "audio_path": it.audio_path, "n_samples": int(len(wav)),
                    "ref": ref, "hyp_raw": hyp_raw,
                    "hyp": " ".join(textnorm.normalize(hyp_raw)),
                    "n_blocks": len(blocks), "n_frames": int(n_feat_total),
                    "tok_ids": tok_ids, "tok_pieces": token_pieces(tokenizer, tok_ids),
                    "tok_block": tok_blocks, "tok_frame": tok_frames,
                    "tok_commit_ms": [round(x, 3) for x in tok_commit],
                    "tok_finish_ms": [round(x, 3) for x in tok_finish],
                    "blocks": blocks,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_done += 1
                if n_done % 200 == 0:
                    el = time.time() - t_sub
                    print(f"[{subset}] {n_done}/{len(items)} {el:.0f}s "
                          f"({n_done/el:.2f} utt/s)", flush=True)
        el = time.time() - t_sub
        summary["subsets"][subset] = {"n_utt": n_done, "wall_s": round(el, 1),
                                      "utt_per_s": round(n_done / max(el, 1e-9), 2),
                                      "out": out_path}
        print(f"[{subset}] done {n_done} in {el:.0f}s", flush=True)

    tag = args.subsets.replace(",", "_")
    sum_path = os.path.join(out_dir, f"summary_tier{args.tier}_{tag}.json")
    with open(sum_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("[done]", sum_path, flush=True)


if __name__ == "__main__":
    main()
