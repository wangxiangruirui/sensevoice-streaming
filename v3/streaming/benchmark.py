"""Use the original v3 audio scorer and paired wall-clock replay for frozen models."""
import json
import os
import sys

import torch
import torch.distributed as dist

import test_eval as scoring
from polish_config import BASE, OUT, POLISH
from product import load_product, online_mode
from v3_model import L, MODEL, PROJECT, digest, load_offline, result_dir

OLD = PROJECT / "runs/baselines/old_e32/best_streaming_ctc.pt"
OLD_SHA = "e077c8d71b08a8b5db6c9d3f07771010184dd40fae98fe310adfc97b65c18b4e"


def control(name):
    if name == "e24":
        return load_product(BASE / "best_streaming_ctc.pt", MODEL, "cuda")
    sv = load_offline(history_floor_frames=0)
    if name == "old_e32":
        assert digest(OLD) == OLD_SHA
        weights = torch.load(OLD, map_location="cpu", mmap=True, weights_only=True)
    elif name == "v2":
        weights = torch.load(PROJECT / "runs/v2/dynamic_selected/best.pt",
                             map_location="cpu", mmap=True, weights_only=False)["model"]
    else:
        raise ValueError(name)
    sv.model.load_state_dict(weights, strict=True)
    return sv.to("cuda").eval()


def report(data):
    out = result_dir()
    scores = json.loads((out / "test_wer_and_audio_latency.json").read_text())
    scoring.report(scores, data)
    if not POLISH:
        return
    prior = json.loads((out / "old_e32_test_audio.json").read_text())
    summary = json.loads((out / "final_summary.json").read_text())
    summary.update(old_e32_sha256=OLD_SHA, name="v3.1", offline_latency_ms=None,
                   offline_wer_pct={"test-clean": 3.216, "test-other": 7.269})
    summary["comparison_audio"]["old_e32"] = prior
    scoring.save("final_summary.json", summary)
    lines = ["", "## v3.1 与旧 v3 e32 同集复测", "",
             "官方离线历史 WER 为 clean 3.216%、other 7.269%。同口径离线延迟未测。", "",
             "|配置|v3.1 WER %|旧 e32 WER %|差值（百分点）|", "|---|---:|---:|---:|"]
    assert scores["cells"].keys() == prior["cells"].keys()
    for key, row in scores["cells"].items():
        other = prior["cells"][key]
        assert (row["utts"], row["words"]) == (other["utts"], other["words"])
        lines.append(f"|{key}|{row['wer']:.3f}|{other['wer']:.3f}|{row['wer']-other['wer']:+.3f}|")
    lines.extend(["", "|配置|样本|模型|共同正确词数|末子词 P50/P90 ms|整词 P50/P90 ms|块 P50/P90 ms|RTF / RTS|",
                  "|---|---|---|---:|---:|---:|---:|---:|"])
    for cfg, groups in data["paired_old_e32"].items():
        for sample, models in groups.items():
            for name, row in models.items():
                def pair(key):
                    return f"{row[key]['p50']:.1f}/{row[key]['p90']:.1f}"
                lines.append(f"|{cfg}|{sample}|{name}|{row['last_piece_ms']['n']}|{pair('last_piece_ms')}|"
                             f"{pair('complete_word_ms')}|{pair('block_finish_delay_ms')}|{row['rtf']:.4f}/{row['rts']:.2f}|")
    report_file = out / "FINAL_V3_POLISH_REPORT.md"
    (out / "FINAL_V3.1_REPORT.md").write_text(report_file.read_text()+"\n".join(lines)+"\n")


def wall(student, items, tokenizer):
    names = ["v2", "e24", "old_e32"] if POLISH else ["v2"]
    models = [student, *(control(name) for name in names)]
    fe = scoring.StreamingFeatureExtractor(cmvn_file=str(MODEL / "am.mvn"), dither=0.)
    chosen = [(sub, i, u) for sub in scoring.LIMITS
              for i, u in enumerate([x for x in items if x["subset"] == sub][:200])]
    shard = chosen[dist.get_rank()::8]
    data = dict(cells={}, sample_ids=[u["utterance_id"] for _, _, u in chosen])
    for r in range(3):
        for c in scoring.TIERS:
            modes = [online_mode(sv, r) for sv in models]
            for mode in modes:
                scoring.replay(mode, shard[0][2], fe, tokenizer.tokens, c, r)
            rows = [(sub, i, *(scoring.replay(mode, u, fe, tokenizer.tokens, c, r) for mode in modes))
                    for sub, i, u in shard]
            shards = scoring.gather(rows)
            if shards:
                for index, name in enumerate(names, 3):
                    table = "cells" if name == "v2" else "paired_"+name
                    data.setdefault(table, {})[f"c{c}_r{r}"] = scoring.summarize(shards, name, index)
                scoring.save("test_wallclock_latency.json", data)
            dist.barrier()
    if dist.get_rank() == 0:
        report(data)


@torch.no_grad()
def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    assert dist.get_world_size() == 8
    torch.backends.cuda.matmul.allow_tf32 = False
    items = [json.loads(line) for line in (PROJECT / "data/manifest_test.jsonl").open()]
    tok = L.SpTokenizer(str(MODEL / "chn_jpn_yue_eng_ko_spectok.bpe.model"), str(MODEL / "tokens.json"))
    mode = sys.argv[1]
    if mode in ("old_e32", "v2"):
        scoring.audio(control(mode), items, tok, mode+"_test_audio.json")
    else:
        sv = load_product(result_dir() / "best_streaming_ctc.pt", MODEL, "cuda")
        ({"audio": scoring.audio, "wall": wall}[mode])(sv, items, tok)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
