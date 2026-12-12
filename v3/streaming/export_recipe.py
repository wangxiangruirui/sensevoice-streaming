"""Write the inference contract alongside each selected state dict."""
import json
from pathlib import Path

from polish_config import BASE, POLISH
from v3_model import MODEL_SHA, SEED, result_dir, write_json, digest


def main():
    out = result_dir()
    selection = json.loads((out / "selection.json").read_text())
    first = json.loads((BASE / "selection.json").read_text())
    assert selection["sha256"] == digest(out / "best_streaming_ctc.pt")
    assert first["source_sha256"] == MODEL_SHA
    assert selection["source_sha256"] == (first["sha256"] if POLISH else MODEL_SHA)
    config = json.loads(Path(__file__).with_name("training_recipe.json").read_text())
    write_json("recipe", dict(config, epochs=32 if POLISH else 24, sha256=selection["sha256"],
                              winner=selection["winner"], stage1_winner=first["winner"],
                              stage1_sha256=first["sha256"], official_sha256=MODEL_SHA, seed=SEED,
                              init_sha256=selection["source_sha256"]))


if __name__ == "__main__":
    main()
