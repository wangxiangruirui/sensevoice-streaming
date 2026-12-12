"""Independent streaming forward for SenseVoice-Small.

This is D's own implementation, written from the public spec, NOT a call into
agent B's reference forward:

  * one block = C ms of new audio, C a multiple of 60 ms, so a full block adds
    exactly C/60 LFR frames (frontend availability: LFR frame j needs raw audio
    up to j*60+55 ms);
  * the four rich-text query frames of the pretrained model are removed, but
    the acoustic sinusoidal position encoding keeps its pretraining phase
    (acoustic frame g gets position g + 1 + pos_offset, pos_offset=4);
  * per layer the FSMN convolution keeps its pretrained 11-tap kernel, reads
    left history from the cache, may look at right frames *inside the current
    block*, and uses zeros past the block's right edge;
  * per layer attention is a strict per-frame causal mask whose earliest
    readable key is max(0, block_start - 2C) and whose latest key is the query
    frame itself (zero right context);
  * after a block is pushed its output is final: later audio can only enter the
    attention cache (window 2C) and the conv cache (5 frames), never modify an
    already committed frame.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import numpy as np
import torch


def lfr_availability(n_samples: int, sr: int = 16000) -> int:
    """Number of LFR frames computable from a raw prefix (snip_edges, lfr 7/6).

    mel frame m needs samples [m*160, m*160+400); LFR frame j needs mel frames
    [j*6-3, j*6+3] (frontend pads 3 mel frames on the left), so it is complete
    at sample j*960+880.
    """
    if n_samples < 880:
        return 0
    return (n_samples - 880) // 960 + 1


class _Cache:
    __slots__ = ("k", "v", "conv_v")

    def __init__(self) -> None:
        self.k: Optional[torch.Tensor] = None   # (1, H, W, dk)
        self.v: Optional[torch.Tensor] = None   # (1, H, W, dk)
        self.conv_v: Optional[torch.Tensor] = None  # (1, 5, D) raw v for FSMN


class StreamingSenseVoice:
    def __init__(self, model, frontend, tokenizer, device: str = "cuda:0",
                 pos_offset: int = 4, win_frames: Optional[int] = None,
                 block_frames: Optional[int] = None, dither: float = 0.0) -> None:
        self.model = model
        self.frontend = frontend
        self.tokenizer = tokenizer
        self.device = device
        self.enc = model.encoder
        # SenseVoiceEncoderSmall = encoders0(1) + encoders(49) -> after_norm
        #                          -> tp_encoders(20) -> tp_norm
        self.layers = [self.enc.encoders0[0]] + list(self.enc.encoders)
        self.tp_layers = list(self.enc.tp_encoders)
        self.pos_offset = pos_offset
        self.win_frames = win_frames if win_frames is not None else (block_frames or 11) * 2
        # Keep the largest window in the cache so that a block-length switch
        # inside one utterance (e.g. 300 -> 960 ms) still finds 2C of history.
        self.cache_frames = max(32, self.win_frames)
        self.block_frames = block_frames or 11
        # The stock WavFrontend ships dither=1.0, which makes features (and thus
        # hidden states) non-reproducible across runs.  Verification must be
        # deterministic, so dither is forced to 0 unless asked otherwise.
        self.dither = dither
        try:
            self.frontend.dither = dither
        except Exception:
            pass
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.caches: List[_Cache] = [_Cache() for _ in self.layers]
        self.tp_caches: List[_Cache] = [_Cache() for _ in self.tp_layers]
        self.audio = np.zeros(0, dtype=np.float32)
        self.n_frames = 0
        self.n_samples = 0

    # -------------------------------------------------------------- frontend
    def features(self, wav: np.ndarray) -> np.ndarray:
        from funasr.utils.load_utils import extract_fbank
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
        with torch.no_grad():
            feat, flen = extract_fbank([x], data_type="sound", frontend=self.frontend)
        return feat[0, : int(flen.reshape(-1)[0])].float().cpu().numpy()


    # --------------------------------------------------------------- encoder
    def _pe(self, positions: torch.Tensor, dim: int) -> torch.Tensor:
        return self.enc.embed.encode(positions, dim, torch.float32)

    def _step_layer(self, layer, x: torch.Tensor, cache: _Cache,
                    start_frame: int) -> torch.Tensor:
        attn = layer.self_attn
        b, t, d = x.shape
        h, dk = attn.h, attn.d_k

        residual = x
        xn = layer.norm1(x)
        qkv = attn.linear_q_k_v(xn)
        q, k, v = torch.split(qkv, h * dk, dim=-1)
        q_h = q.reshape(b, t, h, dk).transpose(1, 2)
        k_h = k.reshape(b, t, h, dk).transpose(1, 2)
        v_h = v.reshape(b, t, h, dk).transpose(1, 2)

        # ---- FSMN (pretrained 11-tap depthwise conv, zero past block edge)
        if cache.conv_v is not None:
            v_in = torch.cat([cache.conv_v, v], dim=1)
        else:
            v_in = v
        xin = v_in.transpose(1, 2)
        xin = attn.pad_fn(xin)                       # (b, d, T+5+5)
        conv = attn.fsmn_block(xin).transpose(1, 2)[:, -t:, :]
        fsmn = conv + v

        # ---- attention over [cached keys | current block keys]
        if cache.k is not None:
            keys = torch.cat([cache.k, k_h], dim=2)
            vals = torch.cat([cache.v, v_h], dim=2)
        else:
            keys, vals = k_h, v_h
        n_key = keys.shape[2]
        key_pos = torch.arange(start_frame - (n_key - t), start_frame + t,
                               device=x.device)
        qry_pos = torch.arange(start_frame, start_frame + t, device=x.device)
        min_key = max(0, start_frame - self.win_frames)
        allowed = (key_pos[None, :] <= qry_pos[:, None]) & (key_pos[None, :] >= min_key)
        scores = torch.matmul(q_h * (dk ** -0.5), keys.transpose(-2, -1))
        scores = scores.masked_fill(~allowed[None, None, :, :], float("-inf"))
        attn_out = torch.matmul(torch.softmax(scores, dim=-1), vals)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, h * dk)
        attn_out = attn.linear_out(attn_out)

        if layer.in_size == layer.size:
            x = residual + attn_out + fsmn
        else:  # first SANM layer projects 560 -> 512 and has no residual input
            x = attn_out + fsmn
        residual = x
        x = residual + layer.feed_forward(layer.norm2(x))

        # ---- update caches with this block's own projections
        with torch.no_grad():
            cache.conv_v = v[:, -5:, :].detach()
            keep = self.cache_frames
            cache.k = keys[:, :, -keep:, :].detach()
            cache.v = vals[:, :, -keep:, :].detach()
        return x

    def forward_block(self, feats_new: np.ndarray) -> Dict[str, torch.Tensor]:
        t = feats_new.shape[0]
        if t == 0:
            return {"hidden": None, "ctc": None, "valid_len": 0}
        start = self.n_frames
        x = torch.from_numpy(feats_new).float().to(self.device).unsqueeze(0)
        x = x * math.sqrt(self.enc.output_size())
        pos = torch.arange(start + 1 + self.pos_offset,
                           start + t + 1 + self.pos_offset,
                           device=x.device)[None, :]
        x = x + self._pe(pos, x.shape[-1])
        for layer, cache in zip(self.layers, self.caches):
            x = self._step_layer(layer, x, cache, start)
        x = self.enc.after_norm(x)
        self.last_main_hidden = x
        for layer, cache in zip(self.tp_layers, self.tp_caches):
            x = self._step_layer(layer, x, cache, start)
        hidden = self.enc.tp_norm(x)
        with torch.no_grad():
            ctc = self.model.ctc.log_softmax(hidden)
        self.n_frames = start + t
        return {"hidden": hidden, "ctc": ctc, "valid_len": t}

    # ------------------------------------------------------------------- api
    def push(self, wav_new: np.ndarray, block_ms: int, is_final: bool) -> Dict:
        """Feed one new audio block, return the committed frames of that block."""
        t0 = time.perf_counter()
        wav_new = np.ascontiguousarray(wav_new, dtype=np.float32)
        self.audio = np.concatenate([self.audio, wav_new])
        self.n_samples += wav_new.shape[0]
        t_feat0 = time.perf_counter()
        feat_all = self.features(self.audio)
        t_feat = time.perf_counter() - t_feat0
        # Frames whose 7-mel-window is fully inside the prefix.  The frontend's
        # last LFR frame duplicates the last mel frame while audio is still
        # arriving; it is only final once the utterance ends.
        if is_final:
            t_avail = feat_all.shape[0]
        else:
            t_avail = min(feat_all.shape[0], lfr_availability(self.n_samples))
        new = feat_all[self.n_frames: t_avail]
        t_enc0 = time.perf_counter()
        out = self.forward_block(new)
        torch.cuda.synchronize()
        t_enc = time.perf_counter() - t_enc0
        return {
            "hidden": out["hidden"],
            "ctc": out["ctc"],
            "valid_len": out["valid_len"],
            "n_samples": self.n_samples,
            "block_ms": block_ms,
            "t_feat_s": t_feat,
            "t_enc_s": t_enc,
            "t_total_s": time.perf_counter() - t0,
        }
