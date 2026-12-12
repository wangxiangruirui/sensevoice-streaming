"""CPU smoke tests for v2 attention masks and cached state.

The test uses a one-layer synthetic attention module so the expected windows
are inspectable without loading FunASR or a multi-gigabyte checkpoint.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from streaming_sensevoice import SenseVoiceStream, StreamState


def make_wrapper() -> SenseVoiceStream:
    sv = SenseVoiceStream.__new__(SenseVoiceStream)
    sv.attention_mode = "block_bidirectional"
    sv.history_multiplier = 2
    sv.n_attn_layers = 1
    sv.d_model = 512
    return sv


class FakeAttention(nn.Module):
    def __init__(self, in_dim: int = 512) -> None:
        super().__init__()
        self.h = 4
        self.d_k = 128
        self.linear_q_k_v = nn.Linear(in_dim, 1536, bias=False)
        with torch.no_grad():
            self.linear_q_k_v.weight.zero_()
            # q and k stay zero, while v is the input.  Attention is uniform.
            self.linear_q_k_v.weight[1024:, :512] = torch.eye(512)
        self.linear_out = nn.Identity()
        self.pad_fn = SimpleNamespace(padding=(5, 5))
        self.fsmn_block = nn.Conv1d(512, 512, 11, groups=512, bias=False)
        nn.init.zeros_(self.fsmn_block.weight)
        self.dropout = nn.Identity()


def empty_state(max_tier: int, history_multiplier: int, mode: str) -> StreamState:
    return StreamState(
        attn=[(
            torch.zeros(1, 4, 0, 128),
            torch.zeros(1, 4, 0, 128),
        )],
        fsmn=[torch.zeros(1, 0, 512)],
        fsmn_len=[0],
        n_frames=0,
        tier_frames=max_tier,
        max_hist_frames=max_tier * history_multiplier,
        history_multiplier=history_multiplier,
        attention_mode=mode,
        batch_size=1,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )


def test_masks() -> None:
    sv = make_wrapper()
    attn = FakeAttention()
    feats = torch.zeros(1, 15, 560)
    feat_lens = torch.tensor([15])
    block_lens = torch.tensor([[5, 5, 5]])
    tiers = torch.tensor([5])

    ctx = sv._build_reference_ctx(
        feats, feat_lens, block_lens, tiers, SimpleNamespace(self_attn=attn),
        attention_mode="block_bidirectional", history_multiplier=2,
    )
    allow = ctx["allow"][0]
    assert allow[0, :5].all() and not allow[0, 5:].any()
    assert allow[4, :5].all() and not allow[4, 5:].any()
    assert allow[5, :10].all() and not allow[5, 10:].any()
    assert allow[9, :10].all() and not allow[9, 10:].any()
    assert allow[10, :15].all() and allow[14, :15].all()

    causal = sv._build_reference_ctx(
        feats, feat_lens, block_lens, tiers, SimpleNamespace(self_attn=attn),
        attention_mode="causal", history_multiplier=2,
    )["allow"][0]
    assert causal[5, :6].all() and not causal[5, 6:].any()
    assert not causal[0, 1:].any()

    wider = sv._build_reference_ctx(
        feats, feat_lens, block_lens, tiers, SimpleNamespace(self_attn=attn),
        attention_mode="block_bidirectional", history_multiplier=3,
    )["allow"][0]
    assert wider[10, :15].all()
    assert ctx["history_multiplier"] == 2
    assert wider[10, :15].all()


def test_cached_attention_and_capacity() -> None:
    sv = make_wrapper()
    attn = FakeAttention()
    x_a = torch.zeros(1, 5, 512)
    x_b = x_a.clone()
    x_b[:, -1, 0] = 1.0

    state_a = empty_state(5, 2, "block_bidirectional")
    state_b = empty_state(5, 2, "block_bidirectional")
    ctx = {
        "n_start": 0,
        "tier": 5,
        "attention_mode": "block_bidirectional",
        "history_multiplier": 2,
    }
    out_a = sv._attn_online(attn, x_a, ctx, state_a, 0)
    out_b = sv._attn_online(attn, x_b, ctx, state_b, 0)
    assert not torch.equal(out_a[:, 0], out_b[:, 0]), "block-bidir query must see block tail"

    causal_a = empty_state(5, 2, "causal")
    causal_b = empty_state(5, 2, "causal")
    causal_ctx = dict(ctx, attention_mode="causal")
    out_ca = sv._attn_online(attn, x_a, causal_ctx, causal_a, 0)
    out_cb = sv._attn_online(attn, x_b, causal_ctx, causal_b, 0)
    assert torch.equal(out_ca[:, 0], out_cb[:, 0]), "causal query must hide block tail"

    state = empty_state(5, 3, "block_bidirectional")
    for start in (0, 5, 10):
        block_ctx = dict(ctx, n_start=start, history_multiplier=3)
        sv._attn_online(attn, x_a, block_ctx, state, 0)
    assert state.cache_frames == 15
    assert state.fsmn_len[0] == 5


def test_empty_final_packet() -> None:
    sv = make_wrapper()
    sv.layers = []
    sv.tp_layers = []
    sv.pos_offset = 4
    sv.model = SimpleNamespace(
        ctc=SimpleNamespace(ctc_lo=nn.Linear(512, 7)),
    )
    state = empty_state(5, 2, "block_bidirectional")
    empty = torch.zeros(1, 0, 560)
    out = sv.forward_online(empty, state, is_final=True)
    assert tuple(out.hidden.shape) == (1, 0, 512)
    assert tuple(out.ctc_logits.shape) == (1, 0, 7)
    assert out.out_lens.tolist() == [0]
    assert state.finished and state.cache_frames == 0


def test_reference_online_equivalence() -> None:
    """The online block path and explicit block reference use equal windows."""
    class Positional:
        def encode(self, positions, dim, dtype):
            return torch.zeros(1, positions.shape[1], dim, dtype=dtype)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_size = 560
            self.size = 512
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()
            self.self_attn = FakeAttention(560)
            self.feed_forward = nn.Identity()
            self.dropout = nn.Identity()

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = Positional()
            self.encoders0 = nn.ModuleList([Layer()])
            self.encoders = nn.ModuleList([])
            self.tp_encoders = nn.ModuleList([])
            self.after_norm = nn.Identity()
            self.tp_norm = nn.Identity()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Encoder()
            self.ctc = SimpleNamespace(ctc_lo=nn.Linear(512, 7, bias=False))

        def forward(self):
            raise AssertionError

    # Registering ctc as a SimpleNamespace is sufficient for the wrapper.  A
    # parameter in the encoder keeps ``sv.dtype`` and ``sv.device`` usable.
    model = Model()
    sv = SenseVoiceStream(model, attention_mode="block_bidirectional", history_multiplier=2)
    feats = torch.randn(1, 10, 560)
    lens = torch.tensor([10])
    blocks = torch.tensor([[5, 5]])
    tier = torch.tensor([5])
    ref = sv.forward_reference(feats, lens, blocks, tier, with_ctc=False, execution="block")
    _, online, _ = sv.forward_online_blocks(
        feats, [5, 5], tier_frames=5, with_ctc=False,
        attention_mode="block_bidirectional", history_multiplier=2,
    )
    assert torch.allclose(ref.hidden, online, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    torch.manual_seed(0)
    test_masks()
    test_cached_attention_and_capacity()
    test_empty_final_packet()
    test_reference_online_equivalence()
    print("model_v2_smoke: PASS")
