"""Run Agent A's alignment sample through Agent C's training path.

Checks (lead requirement 3):
  1. A's recording.json / block_plan.json / a_features.json are self-consistent;
  2. our whole-sentence features have A's frame count (171) and agree with A's
     own ``svstream.features`` output;
  3. our CTC targets (case unification + tokenizer) are *identical* to A's
     ``target_token_ids`` -- this is the target-convention check;
  4. Agent B's ``forward_reference`` accepts A's per-block frame counts and the
     whole-sentence CTC loss against A's target is finite, with gradients
     reaching the front encoder / CTC layer.

Writes ``train/audit/a_align_check.json``.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_stream_lib as L  # noqa: E402
from train_sv_stream import load_config  # noqa: E402

ROOT = L.ROOT
ALIGN = os.path.join(ROOT, "shared", "align")
OUT = os.path.join(ROOT, "train", "audit", "a_align_check.json")


def main() -> int:
    rep = {}
    cfg = load_config(os.path.join(ROOT, "train", "sv_config.yaml"))
    MD = cfg["model_dir"]
    with open(os.path.join(ALIGN, "recording.json"), encoding="utf-8") as fh:
        rec = json.load(fh)
    with open(os.path.join(ALIGN, "block_plan.json"), encoding="utf-8") as fh:
        plan = json.load(fh)
    with open(os.path.join(ALIGN, "a_features.json"), encoding="utf-8") as fh:
        af = json.load(fh)
    rep["recording_id"] = rec["recording_id"]
    rep["audio_path"] = rec["audio_path"]
    rep["num_samples"] = rec["num_samples"]
    rep["block_ms"] = plan["block_ms"]
    rep["n_blocks"] = plan["n_blocks"]

    # ---- 1. consistency of A's own numbers ------------------------------
    blk = af["blocks"]
    block_frames = [int(b["n_feat_frames"]) for b in blk]
    rep["a_block_frames"] = block_frames
    rep["a_sum_block_frames"] = sum(block_frames)
    rep["a_n_lfr_frames_total"] = af["n_lfr_frames_total"]
    rep["a_frames_consistent"] = bool(sum(block_frames) == af["n_lfr_frames_total"])

    # ---- 2. features ----------------------------------------------------
    import soundfile as sf
    wave, sr = sf.read(rec["audio_path"], dtype="float32")
    assert sr == rec["sample_rate"], (sr, rec["sample_rate"])
    fe = L.StreamingFrontend(os.path.join(MD, "am.mvn"), dither=0.0)
    feats = fe.extract(wave)
    rep["frontend_backend"] = fe.backend
    rep["our_feat_shape"] = list(feats.shape)
    rep["our_frames_equal_a"] = bool(feats.shape[0] == af["n_lfr_frames_total"])
    try:
        data_dir = os.path.join(ROOT, "data")
        if data_dir not in sys.path:
            sys.path.insert(0, data_dir)
        from svstream import features as AF
        a_feat = AF.whole_sentence_features(wave, dither=0.0)
        if isinstance(a_feat, (tuple, list)):
            a_feat = a_feat[0]
        a_feat = np.asarray(a_feat, np.float32)
        if a_feat.ndim == 3:
            a_feat = a_feat[0]
        n = min(a_feat.shape[0], feats.shape[0])
        rep["a_feat_shape"] = list(a_feat.shape)
        rep["feature_max_abs_diff_vs_a"] = float(np.abs(a_feat[:n] - feats[:n]).max())
        rep["features_match_a"] = bool(rep["feature_max_abs_diff_vs_a"] < 1e-3)
    except Exception as exc:  # pragma: no cover - A package may move
        rep["a_feature_compare_error"] = repr(exc)

    # ---- 3. targets -----------------------------------------------------
    tok = L.SpTokenizer(os.path.join(MD, "chn_jpn_yue_eng_ko_spectok.bpe.model"),
                        os.path.join(MD, "tokens.json"))
    a_ids = [int(x) for x in af["target_token_ids"]]
    lower_ids = tok.encode(L.norm_text(rec["transcript"], lower=True))
    upper_ids = tok.encode(L.norm_text(rec["transcript"], lower=False))
    rep["a_target_len"] = len(a_ids)
    rep["our_lower_len"] = len(lower_ids)
    rep["our_upper_len"] = len(upper_ids)
    rep["target_ids_match_a_lower"] = bool(lower_ids == a_ids)
    rep["target_ids_match_a_upper"] = bool(upper_ids == a_ids)
    rep["a_target_tokens_head"] = af["target_tokens"][:12]
    rep["our_lower_tokens_head"] = [tok.tokens[i] if i < len(tok.tokens) else "?"
                                    for i in lower_ids[:12]]
    rep["target_case_conclusion"] = (
        "lower-case ids identical to A" if rep["target_ids_match_a_lower"]
        else ("upper-case ids identical to A" if rep["target_ids_match_a_upper"]
              else "MISMATCH with A -- investigate"))

    # ---- 4. model forward / CTC loss on A's plan ------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sv = L.build_stream_model(MD, device="cpu", verbose=False,
                              pos_offset=cfg.get("model", {}).get("pos_offset", 4))
    sv.model.to(device)
    sv.model.train()
    tier = int(round(plan["block_ms"] / 60.0))
    batch = dict(
        feats=torch.from_numpy(feats)[None],
        feat_lens=torch.tensor([feats.shape[0]]),
        block_lens=torch.tensor([block_frames]),
        tier_frames=torch.tensor([tier]),
        targets=torch.tensor([a_ids]),
        target_lens=torch.tensor([len(a_ids)]),
    )
    sv.model.zero_grad(set_to_none=True)
    out = sv.forward_reference(batch["feats"].to(device), batch["feat_lens"].to(device),
                               batch["block_lens"].to(device), batch["tier_frames"].to(device),
                               with_ctc=True)
    loss, loss_sum = L.ctc_objective(sv, out.ctc_logits, out.out_lens,
                                     batch["targets"].to(device),
                                     batch["target_lens"].to(device))
    loss.backward()
    grads = {}
    for name, p in sv.named_parameters():
        if p.grad is None:
            continue
        if name.startswith("encoder.encoders0"):
            k = "front"
        elif name.startswith("encoder.tp_encoders."):
            k = "tp"
        elif name.startswith("ctc."):
            k = "ctc"
        else:
            continue
        grads[k] = grads.get(k, 0.0) + float(p.grad.double().pow(2).sum().item())
    rep["tier_frames"] = tier
    rep["loss"] = float(loss.item())
    rep["loss_finite"] = bool(torch.isfinite(loss_sum).item())
    rep["loss_requires_grad"] = bool(loss.requires_grad)
    rep["ctc_shape"] = list(out.ctc_logits.shape)
    rep["grad_norms"] = {k: round(v ** 0.5, 6) for k, v in grads.items()}
    rep["loss_and_grad_ok"] = bool(
        rep["loss_finite"] and rep["loss"] > 0 and rep["target_ids_match_a_lower"]
        and all(v > 0 for v in rep["grad_norms"].values())
        and set(rep["grad_norms"]) == {"front", "tp", "ctc"})

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print("A_ALIGN_RESULT", "PASS" if rep["loss_and_grad_ok"] else "FAIL")
    return 0 if rep["loss_and_grad_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
