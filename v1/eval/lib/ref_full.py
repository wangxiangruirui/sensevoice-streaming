"""Full-sequence masked reference forward, same semantics as lib/stream.py.

Used only as an internal cross-check of D's own block-cached implementation:
it processes the whole utterance at once with (a) a banded causal attention mask
whose lower bound is block_start - 2C, and (b) the FSMN convolution with zeros
past every block's right edge.

SenseVoiceEncoderSmall = encoders0(1) + encoders(49) -> after_norm
                        -> tp_encoders(20) -> tp_norm
"""
from __future__ import annotations

import math

import numpy as np
import torch


def _run_layer(layer, x: torch.Tensor, allowed: torch.Tensor, block_frames: int) -> torch.Tensor:
    a = layer.self_attn
    t = x.shape[1]
    h, dk = a.h, a.d_k
    dim = a.h * a.d_k
    residual = x
    xn = layer.norm1(x)
    qkv = a.linear_q_k_v(xn)
    q, k, v = torch.split(qkv, dim, dim=-1)
    q_h = q.reshape(1, t, h, dk).transpose(1, 2)
    k_h = k.reshape(1, t, h, dk).transpose(1, 2)
    v_h = v.reshape(1, t, h, dk).transpose(1, 2)

    # FSMN: pretrained 11-tap depthwise conv; frames past the block's right edge
    # are treated as zeros.  Vectorised over all frames (the naive per-frame
    # correction loop was the bottleneck for C=300 ms).
    ksz = a.fsmn_block.weight.shape[-1]
    pad = ksz // 2
    idx = torch.arange(t, device=x.device)
    src = idx[:, None] + torch.arange(ksz, device=x.device)[None, :] - pad
    block_end = ((idx // block_frames) + 1) * block_frames
    block_end = block_end.clamp(max=t)
    valid = (src >= 0) & (src < block_end[:, None])
    src = src.clamp(0, t - 1)
    vg = v[0][src]                                        # (T, K, D)
    w = a.fsmn_block.weight[:, 0, :]                      # (D, K)
    conv = (vg * valid[:, :, None].to(v.dtype) * w.transpose(0, 1)[None, :, :]).sum(dim=1)
    fsmn = conv[None] + v

    scores = torch.matmul(q_h * (dk ** -0.5), k_h.transpose(-2, -1))
    scores = scores.masked_fill(~allowed[None, None, :, :], float("-inf"))
    attn_out = torch.matmul(torch.softmax(scores, dim=-1), v_h)
    attn_out = attn_out.transpose(1, 2).contiguous().view(1, t, h * dk)
    if layer.in_size == layer.size:
        x = residual + a.linear_out(attn_out) + fsmn
    else:  # first SANM layer projects 560 -> 512, no residual input
        x = a.linear_out(attn_out) + fsmn
    x = x + layer.feed_forward(layer.norm2(x))
    return x


def forward_full_causal(enc, feats: np.ndarray, block_frames: int, win_frames: int,
                        device: str = "cuda:0", pos_offset: int = 4,
                        causal: bool = True) -> torch.Tensor:
    dim = enc.output_size()
    x = torch.from_numpy(np.ascontiguousarray(feats)).float().to(device)[None]
    x = x * math.sqrt(dim)
    t = x.shape[1]
    pos = torch.arange(1 + pos_offset, t + 1 + pos_offset, device=device)[None, :]
    x = x + enc.embed.encode(pos, x.shape[-1], torch.float32)

    qpos = torch.arange(t, device=device)
    block_start = (qpos // block_frames) * block_frames
    min_key = torch.clamp(block_start - win_frames, min=0)
    allowed = (qpos[None, :] <= qpos[:, None]) & (qpos[None, :] >= min_key[:, None])
    if not causal:
        allowed = torch.ones_like(allowed)

    main_layers = [enc.encoders0[0]] + list(enc.encoders)
    for layer in main_layers:
        x = _run_layer(layer, x, allowed, block_frames)
    x = enc.after_norm(x)
    for layer in enc.tp_encoders:
        x = _run_layer(layer, x, allowed, block_frames)
    return enc.tp_norm(x)
