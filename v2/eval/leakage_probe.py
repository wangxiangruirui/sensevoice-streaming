"""Waveform-level future-leakage and stream-closing probe.

Run this inside the project container after the v2 model worker has placed its
module under ``model/``.  The probe only uses the public feature extractor and
``init_state``/``forward_online`` API.  It never calls the model's mask builder.
"""
import argparse
import json
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


ROOT = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream"
DEFAULT_AUDIO = os.path.join(
    ROOT,
    "datasets/librispeech/LibriSpeech/test-clean/1089/134686/1089-134686-0000.flac",
)


def load_wave(path: str) -> np.ndarray:
    try:
        import soundfile as sf

        wave, sample_rate = sf.read(path, dtype="float32", always_2d=False)
        if sample_rate != 16000:
            raise ValueError("probe requires 16 kHz audio")
        if wave.ndim != 1:
            wave = wave.mean(axis=1)
        return np.ascontiguousarray(wave, dtype=np.float32)
    except ImportError:
        from funasr.utils.load_utils import load_audio_text_image_video

        wave = load_audio_text_image_video([path], fs=16000, audio_fs=16000, data_type="sound")[0]
        return np.ascontiguousarray(wave.reshape(-1).float().cpu().numpy(), dtype=np.float32)


def run_blocks(sv, wave: np.ndarray, schedule: Sequence[int], device: str) -> Tuple[List[torch.Tensor], List[dict], object]:
    """Run true raw-wave blocks and return detached hidden outputs."""
    sys.path.insert(0, os.path.join(ROOT, "data"))
    from svstream.features import StreamingFeatureExtractor

    frontend = StreamingFeatureExtractor(dither=0.0)
    state = frontend.new_state()
    max_tier = max(schedule)
    stream_state = sv.init_state(batch_size=1, tier_frames=int(schedule[0]), max_tier_frames=max_tier, device=device)
    outputs: List[torch.Tensor] = []
    records: List[dict] = []
    sample_pos = 0
    for index, tier in enumerate(schedule):
        end = min(len(wave), sample_pos + int(tier) * 960)
        raw = wave[sample_pos:end]
        final_audio_block = index == len(schedule) - 1 and end >= len(wave)
        feats, n_out, state = frontend.push(raw, final_audio_block, state)
        if n_out:
            frame_tensor = torch.from_numpy(feats).float().to(device=device).unsqueeze(0)
        else:
            frame_tensor = torch.zeros((1, 0, 560), dtype=torch.float32, device=device)
        out = sv.forward_online(frame_tensor, stream_state, is_final=final_audio_block, tier_frames=int(tier), with_ctc=False)
        outputs.append(out.hidden.detach().cpu())
        records.append({"block": index, "tier_frames": int(tier), "start_sample": sample_pos, "end_sample": end, "n_feat": int(n_out), "is_final": bool(final_audio_block)})
        sample_pos = end
        if sample_pos >= len(wave):
            break
    if sample_pos < len(wave):
        raise RuntimeError("schedule ended before consuming the waveform")
    return outputs, records, stream_state


def run_with_zero_tail(sv, wave: np.ndarray, tier: int, device: str) -> dict:
    """Close an exact block boundary with a genuine zero-frame final packet."""
    sys.path.insert(0, os.path.join(ROOT, "data"))
    from svstream.features import StreamingFeatureExtractor

    frontend = StreamingFeatureExtractor(dither=0.0)
    fstate = frontend.new_state()
    sstate = sv.init_state(batch_size=1, tier_frames=tier, max_tier_frames=tier, device=device)
    feats, n_out, fstate = frontend.push(wave, False, fstate)
    frame_tensor = torch.from_numpy(feats).float().to(device=device).unsqueeze(0)
    first = sv.forward_online(frame_tensor, sstate, is_final=False, tier_frames=tier, with_ctc=False)
    empty = torch.zeros((1, 0, 560), dtype=torch.float32, device=device)
    closed = sv.forward_online(empty, sstate, is_final=True, tier_frames=tier, with_ctc=False)
    return {"n_feat_before_close": int(n_out), "empty_hidden_shape": list(closed.hidden.shape), "finished": bool(sstate.finished), "first_hidden_frames": int(first.hidden.shape[1])}


def compare_prefix(original: Sequence[torch.Tensor], altered: Sequence[torch.Tensor], altered_block: int) -> dict:
    prefix = []
    for index in range(min(altered_block, len(original), len(altered))):
        if original[index].shape != altered[index].shape:
            prefix.append(float("inf"))
        else:
            prefix.append(float((original[index] - altered[index]).abs().max().item()) if original[index].numel() else 0.0)
    future_index = min(altered_block, len(original) - 1, len(altered) - 1)
    future_diff = float((original[future_index] - altered[future_index]).abs().max().item())
    return {"prefix_max_abs_diff": max(prefix) if prefix else 0.0, "prefix_bitwise_identical": all(value == 0.0 for value in prefix), "altered_block_max_abs_diff": future_diff, "future_block_changed": future_diff > 0.0, "altered_block": int(altered_block)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default=DEFAULT_AUDIO)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-dir", default=os.path.join(ROOT, "models", "SenseVoiceSmall"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
    from streaming_sensevoice import load_streaming_sensevoice

    sv = load_streaming_sensevoice(args.model_dir, device=args.device, pos_offset=4)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=args.device)
        state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
        state_dict = {(key[7:] if key.startswith("module.") else key): value for key, value in state_dict.items()}
        sv.load_state_dict(state_dict, strict=False)
    sv.eval()
    wave = load_wave(args.audio)

    tier = 11
    block_samples = tier * 960
    schedule = [tier] * max(1, (len(wave) + block_samples - 1) // block_samples)
    original, records, state = run_blocks(sv, wave, schedule, args.device)
    altered_wave = wave.copy()
    altered_block = min(2, max(0, len(schedule) - 2))
    alter_from = altered_block * block_samples
    rng = np.random.RandomState(17)
    altered_wave[alter_from:] = rng.uniform(-0.2, 0.2, size=len(altered_wave) - alter_from).astype(np.float32)
    altered, _, _ = run_blocks(sv, altered_wave, schedule, args.device)

    dynamic_schedule = [16, 5, 16]
    dynamic_wave = wave[: sum(dynamic_schedule) * 960]
    dynamic_outputs, dynamic_records, dynamic_state = run_blocks(sv, dynamic_wave, dynamic_schedule, args.device)
    exact_audio = wave[:block_samples]
    result = {
        "audio": os.path.abspath(args.audio),
        "device": args.device,
        "schedule": schedule,
        "blocks": records,
        "future_leakage": compare_prefix(original, altered, altered_block),
        "dynamic_large_small_large": {"schedule": dynamic_schedule, "blocks": dynamic_records, "finished": bool(dynamic_state.finished)},
        "zero_tail_close": run_with_zero_tail(sv, exact_audio, tier, args.device),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
