"""Export the ID-ordered token list required by the experiment from SenseVoiceSmall SentencePiece."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    from sentencepiece import SentencePieceProcessor
    sp = SentencePieceProcessor(model_file=str(args.model_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"))
    tokens = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    if len(tokens) != 25055:
        raise ValueError(f"expected the SenseVoiceSmall 25055-token vocabulary, got {len(tokens)}")
    dest = args.model_dir / "tokens.json"
    if dest.exists():
        if json.loads(dest.read_text(encoding="utf-8")) != tokens:
            raise ValueError(f"existing {dest} disagrees with SentencePiece IDs")
    else:
        dest.write_text(json.dumps(tokens, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(tokens)} tokens: {dest}")


if __name__ == "__main__":
    main()
