"""Offline initialization and shared-parameter CTC training model."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from polish_config import V3, BASE, POLISH, OUT, E24, E24_SHA, STEPS, polish_rate

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = V3.parent / "v2"
PROJECT = V3.parent
MODEL = PROJECT / "assets/SenseVoiceSmall"
SEED = 20261125
UPDATES = 2197
TOTAL = STEPS if POLISH else 24 * UPDATES
MODEL_SHA = "833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea"
sys.path.extend([str(V3), str(ROOT / "train")])
import sv_stream_lib as L
from chunk_lookahead import Lookahead, EncoderOutput, build_plan, gather_slots
from streaming_encoder import load_streaming_sensevoice


def result_dir():
    directory = Path(os.environ["V3_RESULTS"]).resolve()
    stage = OUT if POLISH else BASE
    assert directory in (stage, stage / "gate1g")
    return directory


def write_json(name, obj):
    target = result_dir() / (name + ".json")
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_offline(history_floor_frames=30):
    assert digest(MODEL / "model.pt")==MODEL_SHA
    sv = load_streaming_sensevoice(str(MODEL), pos_offset=4, keep_task_embedding=False,
                                   history_multiplier=3, history_floor_frames=history_floor_frames, attention_mode="block_bidirectional",
                                   verbose=False)
    weights = torch.load(MODEL / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    weights = weights.get("state_dict", weights)
    state = sv.model.state_dict()
    assert not sv.info["missing_keys"] and not sv.info["unexpected_keys"], sv.info
    assert set(weights) - set(state) == {"embed.weight"}
    assert set(state) <= set(weights)
    for key, tensor in state.items():
        assert tensor.dtype == weights[key].dtype and torch.equal(tensor, weights[key]), key
    assert len(list(sv.model.parameters())) == 916 and sv.info["n_params_trainable"] == 233990207
    return sv


def load_initial():
    sv = load_offline()
    if POLISH:
        assert digest(E24) == E24_SHA
        weights = torch.load(E24, map_location="cpu", weights_only=True, mmap=True)
        assert len(weights) == 916 and sum(t.numel() for t in weights.values()) == 233990207
        assert all(t.dtype == torch.float32 for t in weights.values())
        sv.model.load_state_dict(weights, strict=True)
    return sv


class LocalZero(Lookahead):
    """Step 1 packed reference specialized to zero preview, with its original online oracle."""

    def forward_reference(self, feats, feat_lens, block_lens, tier_frames,
                          with_ctc=True, return_main_hidden=False):
        left, right = self.layers[0].self_attn.pad_fn.padding
        plan = build_plan(feat_lens.tolist(), block_lens.tolist(), tier_frames.tolist(),
                          0, left, feats.size(1), feats.device, self.history_floor_frames)
        if not plan["source"].numel():
            return self.baseline.forward_reference(feats, feat_lens, block_lens, tier_frames,
                                                   with_ctc, return_main_hidden)
        plan["right"] = right
        plan["masked"] = plan["keys"][:, None, None, :] < 0
        x = gather_slots(self._add_positions(feats.to(self.dtype), 0), plan["source"])
        for layer in self.layers:
            x = self._layer_reference(layer, x, plan)
        x = self.model.encoder.after_norm(x)
        main = gather_slots(x, plan["output"]) if return_main_hidden else None
        for layer in self.tp_layers:
            x = self._layer_reference(layer, x, plan)
        hidden = gather_slots(self.model.encoder.tp_norm(x), plan["output"])
        logits = self.model.ctc.ctc_lo(hidden) if with_ctc else None
        return EncoderOutput(hidden, feat_lens.long(), logits, main)


class RecomputedLookahead(Lookahead):
    """R=2 fallback for the nominal tiers selected by the measured memory gate."""
    def _layer_reference(self, layer, x, ctx):
        from torch.utils.checkpoint import checkpoint
        return checkpoint(super()._layer_reference,layer,x,ctx,use_reentrant=False)


class TrainCTC(torch.nn.Module):
    def __init__(self, sv, recompute_tiers=()):
        super().__init__()
        self.model = sv.model
        self.modes = (LocalZero(sv), Lookahead(sv, 1), Lookahead(sv, 2))
        self.recompute_tiers = frozenset(recompute_tiers)
        self.recomputed = RecomputedLookahead(sv, 2) if self.recompute_tiers else None

    def forward(self, batch, right):
        sv = self.modes[right]
        if right==2 and self.recomputed and batch["tier_frames"][0].item() in self.recompute_tiers:
            sv = self.recomputed
        out = sv.forward_reference(batch["feats"], batch["feat_lens"], batch["block_lens"],
                                   batch["tier_frames"])
        probs = sv.ctc_log_probs(out.ctc_logits)
        loss = F.ctc_loss(probs.transpose(0, 1), batch["targets"], out.out_lens,
                          batch["target_lens"], blank=0, reduction="sum", zero_infinity=False)
        return loss / (batch["target_lens"].float() + 1).sum()


def rate(step):
    if POLISH:
        return polish_rate(step)
    if step <= 1000:
        return 1e-4 * (step / 1000)
    return 5e-6 + 0.5 * (1e-4 - 5e-6) * (1 + math.cos(math.pi * (step - 1000) / (TOTAL - 1000)))


def adam(params):
    return torch.optim.AdamW(params, lr=rate(1), betas=(0.9, 0.98), weight_decay=0.01)

def model_hash(model):
    digestor = hashlib.sha256()
    for key,tensor in model.state_dict().items():
        digestor.update(key.encode())
        digestor.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digestor.hexdigest()
