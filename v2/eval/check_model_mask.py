"""Compare the v2 model's emitted reference mask to the independent oracle.

This is run in the torch 2.11 container.  The expected mask comes from
``reference_semantics.py`` and is never obtained from a model helper.
"""
import json
import os
import sys
from types import SimpleNamespace

import torch
from torch import nn

from reference_semantics import independent_allow_mask


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))
from streaming_sensevoice import SenseVoiceStream, StreamState  # noqa: E402


class FakeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.h = 4
        self.d_k = 128
        self.linear_q_k_v = nn.Linear(512, 1536, bias=False)
        with torch.no_grad():
            self.linear_q_k_v.weight.zero_()
            self.linear_q_k_v.weight[1024:, :] = torch.eye(512)
        self.linear_out = nn.Identity()
        self.pad_fn = SimpleNamespace(padding=(5, 5))
        self.fsmn_block = nn.Conv1d(512, 512, 11, groups=512, bias=False)
        nn.init.zeros_(self.fsmn_block.weight)
        self.dropout = nn.Identity()


def wrapper():
    sv = SenseVoiceStream.__new__(SenseVoiceStream)
    sv.attention_mode = "block_bidirectional"
    sv.history_multiplier = 2
    sv.n_attn_layers = 1
    sv.d_model = 512
    return sv


def state(tier, multiplier, mode):
    return StreamState(
        attn=[(torch.zeros(1, 4, 0, 128), torch.zeros(1, 4, 0, 128))],
        fsmn=[torch.zeros(1, 0, 512)],
        fsmn_len=[0], n_frames=0, tier_frames=tier,
        max_hist_frames=tier * multiplier, history_multiplier=multiplier,
        attention_mode=mode, batch_size=1, dtype=torch.float32,
        device=torch.device("cpu"),
    )


def compare_case(blocks, multiplier, mode, tiers=None):
    sv = wrapper()
    attn = FakeAttention()
    total = sum(blocks)
    features = torch.zeros(1, total, 560)
    feat_lens = torch.tensor([total])
    tier_tensor = torch.tensor([tiers[0] if tiers else blocks[0]])
    tier_per_block = torch.tensor([tiers]) if tiers else None
    got = sv._build_reference_ctx(
        features, feat_lens, torch.tensor([blocks]), tier_tensor,
        SimpleNamespace(self_attn=attn), attention_mode=mode,
        tier_per_block=tier_per_block, history_multiplier=multiplier,
    )["allow"][0].tolist()
    want = independent_allow_mask(
        blocks, multiplier, mode=mode, tier_per_block=tiers,
    )
    if got != want:
        raise AssertionError("model reference mask differs from independent semantic oracle")
    return {"blocks": blocks, "history_multiplier": multiplier, "mode": mode, "rows": total}


def branch_witness():
    sv = wrapper()
    attn = FakeAttention()
    x_a = torch.zeros(1, 5, 512)
    x_b = x_a.clone()
    x_b[:, -1, 0] = 1.0
    bidir_a = sv._attn_online(attn, x_a, {"n_start": 0, "tier": 5, "attention_mode": "block_bidirectional", "history_multiplier": 2}, state(5, 2, "block_bidirectional"), 0)
    bidir_b = sv._attn_online(attn, x_b, {"n_start": 0, "tier": 5, "attention_mode": "block_bidirectional", "history_multiplier": 2}, state(5, 2, "block_bidirectional"), 0)
    causal_a = sv._attn_online(attn, x_a, {"n_start": 0, "tier": 5, "attention_mode": "causal", "history_multiplier": 2}, state(5, 2, "causal"), 0)
    causal_b = sv._attn_online(attn, x_b, {"n_start": 0, "tier": 5, "attention_mode": "causal", "history_multiplier": 2}, state(5, 2, "causal"), 0)
    return {"bidir_block_start_changed": bool(not torch.equal(bidir_a[:, 0], bidir_b[:, 0])), "causal_block_start_unchanged": bool(torch.equal(causal_a[:, 0], causal_b[:, 0]))}


def reference_online_parity():
    sv = wrapper()
    attn = FakeAttention()
    torch.manual_seed(23)
    first = torch.randn(1, 5, 512)
    second = torch.randn(1, 5, 512)
    kv = [(None, None)]
    fs = [None]
    reference_first = sv._attn_block(attn, first, 0, 0, 5, 5, kv, fs, "block_bidirectional", 2)
    reference_second = sv._attn_block(attn, second, 0, 5, 5, 5, kv, fs, "block_bidirectional", 2)
    online_state = state(5, 2, "block_bidirectional")
    online_first = sv._attn_online(attn, first, {"n_start": 0, "tier": 5, "attention_mode": "block_bidirectional", "history_multiplier": 2}, online_state, 0)
    online_state.n_frames = 5
    online_second = sv._attn_online(attn, second, {"n_start": 5, "tier": 5, "attention_mode": "block_bidirectional", "history_multiplier": 2}, online_state, 0)
    first_diff = float((reference_first - online_first).abs().max().item())
    second_diff = float((reference_second - online_second).abs().max().item())
    if first_diff > 1e-6 or second_diff > 1e-6:
        raise AssertionError("synthetic block reference and online attention diverged")
    return {"first_max_abs_diff": first_diff, "second_max_abs_diff": second_diff}


def main():
    result = {
        "mask_cases": [
            compare_case([5, 5, 5], 2, "block_bidirectional"),
            compare_case([5, 5, 5], 2, "causal"),
            compare_case([5, 5, 2], 2, "block_bidirectional", [5, 5, 5]),
            compare_case([5, 16, 5], 2, "block_bidirectional", [5, 16, 5]),
        ],
        "branch_witness": branch_witness(),
        "reference_online_parity": reference_online_parity(),
    }
    if not result["branch_witness"]["bidir_block_start_changed"] or not result["branch_witness"]["causal_block_start_unchanged"]:
        raise AssertionError("attention branch witness failed")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
