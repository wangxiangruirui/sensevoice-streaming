"""Explicit vectorized-vs-online numerical comparison for v2.

The call to ``execution=\"vectorized\"`` is intentional.  This script is a
numerical diagnostic, while ``check_model_mask.py`` remains the semantic check
against the independent mask oracle.
"""
import argparse
import json
import os
import sys
from typing import Sequence

import torch


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def online_blocks(sv, feats, block_lens: Sequence[int], tiers: Sequence[int], device: str):
    state = sv.init_state(
        batch_size=1, tier_frames=int(tiers[0]),
        max_tier_frames=max(int(v) for v in tiers), device=device,
        attention_mode=sv.attention_mode, history_multiplier=sv.history_multiplier,
    )
    outputs = []
    cursor = 0
    for index, length in enumerate(block_lens):
        chunk = feats[:, cursor : cursor + int(length)]
        outputs.append(sv.forward_online(
            chunk, state, is_final=index == len(block_lens) - 1,
            tier_frames=int(tiers[index]), attention_mode=sv.attention_mode,
            history_multiplier=sv.history_multiplier, with_ctc=True,
        ))
        cursor += int(length)
    return torch.cat([item.hidden for item in outputs], dim=1), torch.cat([item.ctc_logits for item in outputs], dim=1)


def compare(sv, block_lens: Sequence[int], tiers: Sequence[int], device: str) -> dict:
    total = sum(int(value) for value in block_lens)
    torch.manual_seed(31 + total)
    feats = torch.randn(1, total, 560, device=device)
    feat_lens = torch.tensor([total], dtype=torch.long, device=device)
    lens = torch.tensor([list(block_lens)], dtype=torch.long, device=device)
    tier = torch.tensor([int(tiers[0])], dtype=torch.long, device=device)
    per_block = torch.tensor([list(tiers)], dtype=torch.long, device=device)
    vectorized = sv.forward_reference(
        feats, feat_lens, lens, tier, with_ctc=True,
        execution="vectorized", attention_mode=sv.attention_mode,
        history_multiplier=sv.history_multiplier, tier_per_block=per_block,
    )
    block = sv.forward_reference(
        feats, feat_lens, lens, tier, with_ctc=True,
        execution="block", attention_mode=sv.attention_mode,
        history_multiplier=sv.history_multiplier, tier_per_block=per_block,
    )
    online_hidden, online_logits = online_blocks(sv, feats, block_lens, tiers, device)
    vector_hidden, block_hidden, online_hidden = vectorized.hidden.detach(), block.hidden.detach(), online_hidden.detach()
    vector_logits, block_logits, online_logits = vectorized.ctc_logits.detach(), block.ctc_logits.detach(), online_logits.detach()
    return {
        "block_lens": list(block_lens), "tiers": list(tiers),
        "vectorized_block_max_abs": float((vector_hidden - block_hidden).abs().max().item()),
        "vectorized_online_max_abs": float((vector_hidden - online_hidden).abs().max().item()),
        "block_online_max_abs": float((block_hidden - online_hidden).abs().max().item()),
        "vectorized_block_ctc_max_abs": float((vector_logits - block_logits).abs().max().item()),
        "vectorized_online_ctc_max_abs": float((vector_logits - online_logits).abs().max().item()),
        "vectorized_block_argmax_agree": float((vector_logits.argmax(-1) == block_logits.argmax(-1)).float().mean().item()),
        "vectorized_online_argmax_agree": float((vector_logits.argmax(-1) == online_logits.argmax(-1)).float().mean().item()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-dir", default=os.path.join(os.path.dirname(ROOT), "assets", "SenseVoiceSmall"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    sys.path.insert(0, os.path.join(ROOT, "model"))
    from streaming_sensevoice import load_streaming_sensevoice

    checkpoint = None
    mode = "block_bidirectional"
    history = 2
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
        cfg = checkpoint["config"]["model"]
        mode, history = cfg["attention_mode"], cfg["history_multiplier"]
    sv = load_streaming_sensevoice(args.model_dir, device=args.device, pos_offset=4,
                                   attention_mode=mode, history_multiplier=history)
    if checkpoint is not None:
        sv.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
    sv.eval()
    with torch.no_grad():
        fixed = compare(sv, [5, 5, 5, 2], [5, 5, 5, 5], args.device)
        dynamic = compare(sv, [16, 5, 16, 4], [16, 5, 16, 16], args.device)
    result = {"device": args.device, "attention_mode": mode, "history_multiplier": history, "execution": "vectorized", "fixed": fixed, "dynamic": dynamic}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
