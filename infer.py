"""Decode a 16 kHz mono WAV/FLAC file one packet at a time with v1 or v2."""
import argparse
import importlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "v2"), required=True)
    parser.add_argument("--checkpoint", required=True, type=Path, help="trusted project training checkpoint")
    parser.add_argument("--model-dir", type=Path, default=Path("assets/SenseVoiceSmall"))
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--chunk-ms", type=int, choices=range(300, 961, 60), default=300)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import soundfile as sf
    import torch
    from sentencepiece import SentencePieceProcessor

    root = Path(__file__).resolve().parent
    sys.path[:0] = [str(root / args.version / "model"), str(root / "data")]
    from svstream.features import StreamingFeatureExtractor
    module = importlib.import_module("streaming_sensevoice_online" if args.version == "v1" else "streaming_sensevoice")
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    cfg = ck["config"]["model"]
    has_mode = "attention_mode" in cfg and "history_multiplier" in cfg
    if has_mode != (args.version == "v2"):
        parser.error("checkpoint configuration does not match the selected version")
    mode = {k: cfg[k] for k in ("attention_mode", "history_multiplier")} if has_mode else {}
    sv = module.load_streaming_sensevoice(str(args.model_dir), device="cpu",
                                          pos_offset=cfg["pos_offset"], verbose=False, **mode)
    sv.model.load_state_dict(ck["model"], strict=True)
    del ck
    sv.model.to(args.device).eval()
    tokenizer = SentencePieceProcessor(model_file=str(args.model_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"))
    frontend = StreamingFeatureExtractor(cmvn_file=str(args.model_dir / "am.mvn"), dither=0.0)
    feature_state = frontend.new_state()
    tier = args.chunk_ms // 60
    state = sv.init_state(batch_size=1, tier_frames=tier, max_tier_frames=tier, device=args.device)
    ids = []
    previous = None
    with torch.inference_mode(), sf.SoundFile(args.audio) as audio:
        if audio.samplerate != 16000 or audio.channels != 1 or len(audio) == 0:
            parser.error("expected a nonempty 16 kHz mono recording")
        for chunk in audio.blocks(blocksize=args.chunk_ms * 16, dtype="float32"):
            final = audio.tell() == len(audio)
            features, n, feature_state = frontend.push(chunk, final, feature_state)
            feats = torch.as_tensor(features, device=args.device).unsqueeze(0)
            out = sv.forward_online(feats, state, is_final=final, tier_frames=tier)
            if int(out.out_lens.item()) != n:
                raise ValueError("frontend and encoder returned inconsistent frame counts")
            for idx in out.ctc_logits[0].argmax(-1).tolist():
                if idx != previous and idx != sv.blank_id:
                    ids.append(idx)
                previous = idx
    if not (feature_state.closed and state.finished):
        raise RuntimeError("stream did not close")
    print(json.dumps({"transcript": tokenizer.decode(ids), "frames": state.n_frames,
                      "chunk_ms": args.chunk_ms}, ensure_ascii=False))


if __name__ == "__main__":
    main()
