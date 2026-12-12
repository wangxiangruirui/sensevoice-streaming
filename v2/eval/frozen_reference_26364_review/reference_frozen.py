"""Score the frozen dynamic model with its training-time masked reference."""
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.utils.data import DataLoader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "train"))
import sv_stream_lib as L

SHA = "9ba6bd0cd7041da909ec16fe7a6f63b9ec29b2c5a2c6f5b3bb43c94aab4a4ac4"
TIERS = (5, 6, 11, 16)
EXPECTED = {"test-clean": (2620, 52576), "test-other": (2939, 52343)}


@torch.inference_mode()
def main():
    device = torch.device("cuda:0")
    run = ROOT / "train/runs/dynamic_selected"
    ckpt = run / "best.pt"
    with ckpt.open("rb") as src:
        assert hashlib.file_digest(src, "sha256").hexdigest() == SHA
    state = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
    cfg = state["config"]
    m = cfg["model"]
    assert (state["epoch"], state["global_step"], m["attention_mode"],
            m["history_multiplier"], m["pos_offset"]) == (11, 26364, "block_bidirectional", 3, 4)
    model_dir = Path(cfg["model_dir"])
    sv = L.build_stream_model(str(model_dir), device="cpu", pos_offset=4,
                              attention_mode="block_bidirectional", history_multiplier=3)
    sv.model.load_state_dict(state["model"], strict=True)
    del state
    sv.model.to(device).eval()
    frontend = L.StreamingFrontend(str(model_dir / "am.mvn"), dither=0.0)
    tokenizer = L.SpTokenizer(str(model_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"),
                              str(model_dir / "tokens.json"))
    summary = dict(checkpoint=str(ckpt), sha256=SHA, epoch_zero_based=11, step=26364,
                   attention_mode="block_bidirectional", history_multiplier=3, pos_offset=4,
                   execution="whole_utterance_masked_vectorized", frontend=frontend.backend,
                   torch_version=torch.__version__, accelerator=torch.cuda.get_device_name(0),
                   precision="float32", seed=cfg["seed"], cells={})
    print("loaded", SHA, frontend.backend, flush=True)
    for subset, (n_utt, n_words) in EXPECTED.items():
        data = cfg["data"]
        items = L.load_items(subset, data["json_dir"], data["source"])
        ds = L.LibriSpeechStreamDataset(items, tokenizer, frontend, TIERS, seed=cfg["seed"],
                fixed_tier=TIERS[0], min_frames=data["min_frames"], max_frames=data["max_frames"],
                dither=0.0, target_case=data["target_case"])
        expected = {x["utt_id"] for x in items}
        assert len(ds) == len(expected) == n_utt, (subset, len(ds), len(expected), ds.rejected)
        sampler = L.BucketBatchSampler([x["t_est"] for x in ds.items], cfg["val"]["batch_size"],
                                       seed=cfg["seed"], epoch=0)
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=L.collate_stream,
                            num_workers=4, pin_memory=True)
        seen = set()
        errs = dict.fromkeys(TIERS, 0)
        denominator = 0
        with ExitStack() as stack:
            files = {t: stack.enter_context((OUT / f"{subset}_{t*60}.jsonl.part").open(
                "x", encoding="utf8")) for t in TIERS}
            for bi, batch in enumerate(loader):
                names = batch["utt_ids"]
                assert len(set(names)) == len(names) and not seen.intersection(names)
                seen.update(names)
                refs = [L.normalize_hyp(L.norm_text(text)) for text in batch["transcripts"]]
                denominator += sum(map(len, refs))
                feats = batch["feats"].to(device)
                lengths = batch["feat_lens"]
                lengths_gpu = lengths.to(device)
                for tier in TIERS:
                    pos = torch.arange(0, int(lengths.max()), tier)
                    blocks = (lengths[:, None] - pos).clamp(min=0, max=tier).to(device)
                    out = sv.forward_reference(feats, lengths_gpu, blocks,
                            torch.full_like(lengths_gpu, tier), with_ctc=True,
                            attention_mode="block_bidirectional", history_multiplier=3,
                            conv_mode="streaming", execution="vectorized")
                    pred = out.ctc_logits.argmax(-1).cpu().tolist()
                    del out
                    for key, raw_ref, ref, steps, row in zip(names, batch["transcripts"], refs, lengths, pred):
                        tokens = L.greedy_decode(row[:int(steps)])
                        hyp = L.normalize_hyp(tokenizer.decode(tokens))
                        e, r = L.words_wer(ref, hyp)
                        errs[tier] += e
                        record = dict(key=key, ref=" ".join(ref), hyp=" ".join(hyp),
                                      raw_ref=raw_ref, tok_ids=tokens, errors=e, ref_words=r)
                        files[tier].write(json.dumps(record, ensure_ascii=False) + "\n")
                if (bi + 1) % 50 == 0:
                    print(subset, len(seen), n_utt, flush=True)
                    for fp in files.values():
                        fp.flush()
        assert seen == expected and denominator == n_words, (subset, len(seen), denominator, n_words)
        for tier in TIERS:
            name = f"{subset}_{tier*60}.jsonl"
            os.rename(OUT / (name + ".part"), OUT / name)
            cell = dict(subset=subset, tier_ms=tier*60, utts=len(seen), errors=errs[tier],
                        ref_words=denominator, wer=100.0*errs[tier]/denominator)
            summary["cells"][f"{subset}@{tier*60}ms"] = cell
            print(json.dumps(cell), flush=True)
        with (OUT / f"{subset}.summary.json").open("x") as dest:
            json.dump({k:v for k,v in summary["cells"].items() if k.startswith(subset)}, dest, indent=2)
    with (OUT / "summary.json").open("x") as dest:
        json.dump(summary, dest, indent=2)


if __name__ == "__main__":
    main()
