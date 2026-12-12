"""Diagnose the high pretrained WER: isolate features/targets vs streaming mask.

For 12 dev-clean utterances and two tiers, decodes greedy CTC under
  (a) streaming mask (production setting)          pos_offset 4
  (b) full attention + full conv (offline replica) pos_offset 4
  (c) full attention + full conv                   pos_offset 0
  (d) streaming mask                               pos_offset 0
and prints WER + one decoded sample per cell.  If (b) is good, features and
targets are fine and the gap is the streaming visibility rule; if (b) is also
bad, the problem is upstream (features / token ids / positions).
"""
import os, sys, random
import torch
import numpy as np

sys.path.insert(0, "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/train")
import sv_stream_lib as L

MD = "/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/models/SenseVoiceSmall"
JSON = "/hpc_stor03/sjtu_home/xiangrui.wang/librispeech-word-timestamps-v1/json"
dev = torch.device("cuda")
sv = L.build_stream_model(MD, device="cpu", verbose=False, pos_offset=4)
sv.model.to(dev)
sv.model.eval()
tok = L.SpTokenizer(os.path.join(MD, "chn_jpn_yue_eng_ko_spectok.bpe.model"),
                    os.path.join(MD, "tokens.json"))
fe = L.StreamingFrontend(os.path.join(MD, "am.mvn"), dither=0.0)
items = L.load_subset_items(JSON, "dev-clean")
random.Random(7).shuffle(items)
items = items[:12]
ds = L.LibriSpeechStreamDataset(items, tok, fe, [11], seed=0, fixed_tier=11)
print("utterances kept:", len(ds), "backend", fe.backend)


def run(tier, attn, conv, pos):
    sv.pos_offset = pos
    ds.set_fixed_tier(tier)
    ids = list(range(len(ds)))
    err = tot = 0
    sample = None
    for i in range(0, len(ids), 4):
        batch = L.collate_stream([ds[j] for j in ids[i:i + 4]])
        with torch.no_grad():
            out = sv.forward_reference(
                batch["feats"].to(dev), batch["feat_lens"].to(dev),
                batch["block_lens"].to(dev), batch["tier_frames"].to(dev),
                attention_mode=attn, conv_mode=conv)
        pred = out.ctc_logits.argmax(-1).cpu().tolist()
        for b in range(len(batch["utt_ids"])):
            n = int(batch["feat_lens"][b])
            hyp = L.normalize_hyp(tok.decode(L.greedy_decode(pred[b][:n])))
            ref = L.normalize_hyp(L.norm_text(batch["transcripts"][b]))
            e, r = L.words_wer(ref, hyp)
            err += e
            tot += r
            if sample is None:
                sample = (" ".join(ref[:8]), " ".join(hyp[:8]))
    return 100.0 * err / max(1, tot), sample


for tier in (5, 11, 16):
    for tag, attn, conv, pos in (("stream_p4", "streaming", "streaming", 4),
                                 ("full_p4", "full", "full", 4),
                                 ("full_p0", "full", "full", 0),
                                 ("stream_p0", "streaming", "streaming", 0)):
        wer, sample = run(tier, attn, conv, pos)
        print(f"tier={tier:2d} ({tier*60:3d}ms) {tag:10s} WER={wer:6.2f}%  "
              f"REF={' '.join(sample[0])!r}  HYP={' '.join(sample[1])!r}", flush=True)
print("PROBE_OK")
