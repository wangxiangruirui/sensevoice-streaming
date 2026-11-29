"""Shared library for streaming SenseVoice full-parameter fine-tuning (Agent C).

Contains, and only contains, the pieces the trainer / audit / smoke scripts share:
  * kaldi fbank + LFR(7,6) + CMVN frontend (identical maths to funasr WavFrontend,
    re-implemented locally so the training job has no funasr-frontend dependency);
  * SentencePiece tokenizer over the pretrained tokens.json vocabulary;
  * LibriSpeech word-timestamp JSON index -> chunked streaming dataset;
  * bucketing batch sampler, collate, greedy CTC decode and WER;
  * model construction through Agent B's streaming wrapper;
  * checkpoint save/load and seeding helpers.

Everything here is training-side only.  The streaming encoder itself lives in
``model/streaming_sensevoice.py`` (Agent B) and is imported, never copied.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

FEAT_DIM = 560          # 80 mel x LFR m=7
FRAME_MS = 60.0         # 1 encoder feature frame = lfr_n(6) x 10 ms
BLANK_ID = 0
SAMPLE_RATE = 16000

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# frontend: kaldi fbank -> LFR(7,6) -> CMVN
# ---------------------------------------------------------------------------
def load_cmvn(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse a kaldi am.mvn file into (means, vars) float64 vectors."""
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    means: List[float] = []
    vars_: List[float] = []
    for i, line in enumerate(lines):
        item = line.split()
        if not item:
            continue
        if item[0] == "<AddShift>":
            nxt = lines[i + 1].split()
            if nxt and nxt[0] == "<LearnRateCoef>":
                means = [float(x) for x in nxt[3:(len(nxt) - 1)]]
        elif item[0] == "<Rescale>":
            nxt = lines[i + 1].split()
            if nxt and nxt[0] == "<LearnRateCoef>":
                vars_ = [float(x) for x in nxt[3:(len(nxt) - 1)]]
    return np.asarray(means, np.float64), np.asarray(vars_, np.float64)


def apply_lfr(inputs: np.ndarray, lfr_m: int, lfr_n: int) -> np.ndarray:
    """Low frame rate stacking, byte-for-byte the funasr ``apply_lfr``."""
    out = []
    t = inputs.shape[0]
    t_lfr = int(np.ceil(t / lfr_n))
    left = np.tile(inputs[0], ((lfr_m - 1) // 2, 1))
    inputs = np.vstack((left, inputs))
    t = t + (lfr_m - 1) // 2
    for i in range(t_lfr):
        if lfr_m <= t - i * lfr_n:
            out.append(inputs[i * lfr_n: i * lfr_n + lfr_m].reshape(1, -1))
        else:  # last LFR frame: repeat the final raw frame
            num_pad = lfr_m - (t - i * lfr_n)
            frame = inputs[i * lfr_n:].reshape(-1)
            for _ in range(num_pad):
                frame = np.hstack((frame, inputs[-1]))
            out.append(frame)
    return np.vstack(out).astype(np.float32)


class StreamingFrontend:
    """fbank(80) + LFR(7,6) + CMVN producing [T, 560] features.

    Backend preference: kaldi_native_fbank -> funasr WavFrontend -> torchaudio.
    Using funasr's own module when present is deliberate: it is the frontend the
    pretrained model and the evaluation pipeline (Agent D via funasr AutoModel)
    actually use, so training features and eval features cannot drift.
    ``self.backend`` records the resolved choice in every log/report.
    """

    def __init__(self, cmvn_file: str, dither: float = 0.0,
                 n_mels: int = 80, lfr_m: int = 7, lfr_n: int = 6):
        self.lfr_m = lfr_m
        self.lfr_n = lfr_n
        self.dither = float(dither)
        self.n_mels = n_mels
        self.mean, self.var = load_cmvn(cmvn_file)
        self._knf = None
        self._funasr = None
        self.backend = "torchaudio"
        self._fallback_reason = None
        try:
            import kaldi_native_fbank as knf
            opts = knf.FbankOptions()
            opts.frame_opts.samp_freq = SAMPLE_RATE
            opts.frame_opts.dither = float(dither)
            opts.frame_opts.window_type = "hamming"
            opts.frame_opts.frame_shift_ms = 10.0
            opts.frame_opts.frame_length_ms = 25.0
            opts.mel_opts.num_bins = n_mels
            opts.energy_floor = 0.0
            opts.frame_opts.snip_edges = True
            self._knf = knf
            self.opts = opts
            self.backend = "kaldi_native_fbank"
            return
        except Exception as exc:
            self._fallback_reason = repr(exc)
        try:
            from funasr.frontends.wav_frontend import WavFrontend
            self._funasr = WavFrontend(
                cmvn_file=cmvn_file, fs=SAMPLE_RATE, window="hamming",
                n_mels=n_mels, frame_length=25, frame_shift=10,
                lfr_m=lfr_m, lfr_n=lfr_n, dither=dither)
            self._funasr.eval()
            self.backend = "funasr_wavfrontend"
            return
        except Exception as exc:
            self._fallback_reason = repr(exc)
        import torchaudio.compliance.kaldi as _kaldi  # noqa: F401

    def extract(self, wav: np.ndarray) -> np.ndarray:
        if self._funasr is not None:
            import torch
            with torch.no_grad():
                feat, _flen = self._funasr(
                    input=torch.from_numpy(np.ascontiguousarray(wav, np.float32))[None],
                    input_lengths=torch.tensor([int(wav.shape[0])]))
            return np.asarray(feat[0].numpy(), np.float32)
        mat = self.fbank(wav)
        if mat.shape[0] == 0:
            return np.zeros((0, FEAT_DIM), np.float32)
        mat = apply_lfr(mat, self.lfr_m, self.lfr_n)
        return ((mat + self.mean[:FEAT_DIM]) * self.var[:FEAT_DIM]).astype(np.float32)

    def fbank(self, wav: np.ndarray) -> np.ndarray:
        if self._knf is not None:
            fb = self._knf.OnlineFbank(self.opts)
            fb.accept_waveform(SAMPLE_RATE, (wav * 32768.0).tolist())
            n = fb.num_frames_ready
            mat = np.empty((n, self.opts.mel_opts.num_bins), np.float32)
            for i in range(n):
                mat[i, :] = fb.get_frame(i)
            return mat
        import torch
        import torchaudio.compliance.kaldi as K
        t = torch.from_numpy(np.ascontiguousarray(wav * 32768.0, np.float32))[None]
        fb = K.fbank(t, num_mel_bins=self.n_mels, frame_length=25,
                     frame_shift=10, window_type="hamming",
                     dither=float(self.dither), snip_edges=True,
                     energy_floor=0.0)
        return fb.numpy().astype(np.float32)


def est_feat_frames(num_samples: int) -> int:
    """Exact feature-frame count for snip_edges=True, lfr_m=7, lfr_n=6."""
    n_fbank = (int(num_samples) - 400) // 160 + 1
    if n_fbank <= 0:
        return 0
    return int(math.ceil(n_fbank / 6.0))


# ---------------------------------------------------------------------------
# tokenizer
# ---------------------------------------------------------------------------
class SpTokenizer:
    """SentencePiece over the pretrained vocab; ids resolved via tokens.json."""

    def __init__(self, sp_model: str, tokens_json: str):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=sp_model)
        with open(tokens_json, "r", encoding="utf-8") as fh:
            self.tokens: List[str] = json.load(fh)
        self.piece2id = {p: i for i, p in enumerate(self.tokens)}
        self.vocab_size = len(self.tokens)
        self.n_oov = 0

    def encode(self, text: str) -> List[int]:
        ids = []
        for piece in self.sp.encode(text, out_type=str):
            tid = self.piece2id.get(piece)
            if tid is None:
                self.n_oov += 1
                tid = 0  # <unk>; also the CTC blank id in this vocabulary
            ids.append(tid)
        return ids

    def decode(self, ids: Sequence[int], strip_special: bool = True) -> str:
        out = []
        for i in ids:
            if strip_special and i in (0, 1, 2):
                continue
            if 0 <= i < len(self.tokens):
                out.append(self.tokens[i])
        return "".join(out).replace("\u2581", " ").strip()


def norm_text(text: str, lower: bool = True) -> str:
    """Reference-side normalisation for CTC targets.

    Case unification follows Agent A's ``svstream.targets.unify_case``: the
    pretrained SentencePiece vocabulary is dominated by lower-case pieces, and
    encoding the raw upper-case LibriSpeech transcript would explode words into
    characters.  Upper case is kept only for the WER reference side, where the
    scorer upper-cases anyway.
    """
    text = (text or "").upper().replace("-", " ").replace("/", " ")
    keep = []
    for ch in text:
        if ("A" <= ch <= "Z") or ch == "'" or ch == " ":
            keep.append(ch)
    out = " ".join("".join(keep).split())
    return out.lower() if lower else out


def greedy_decode(ids: Sequence[int]) -> List[int]:
    """CTC greedy collapse: drop blanks, merge repeats."""
    out: List[int] = []
    prev = None
    for i in ids:
        i = int(i)
        if i != BLANK_ID and i != prev:
            out.append(i)
        prev = i
    return out


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_subset_items(json_dir: str, subset: str) -> List[dict]:
    path = os.path.join(json_dir, subset + ".json")
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    root = os.environ.get("LIBRISPEECH_ROOT") or d.get("audio_root")
    items = []
    for u in d["utterances"]:
        items.append(dict(
            utt_id=u["utterance_id"],
            subset=subset,
            audio=os.path.join(root, u["audio"]),
            num_samples=int(u["num_samples"]),
            duration_ms=int(u.get("duration_ms", 0)),
            transcript=u["transcript"],
            words=u.get("words") or [],
        ))
    return items


def load_items(subset: str, json_dir: str, source: str = "auto") -> List[dict]:
    """Load one subset's utterances from A's manifest, else the raw timestamp JSON.

    ``source``: ``auto`` (A's ``data/svstream`` package when importable),
    ``svstream`` (A only, raise on failure) or ``json`` (raw timestamp-v1).
    """
    if source in ("auto", "svstream"):
        try:
            data_dir = os.path.join(os.path.dirname(ROOT), "data")
            if data_dir not in sys.path:
                sys.path.insert(0, data_dir)
            from svstream import manifest as M
            out = []
            for u in M.load_split(subset, json_dir=json_dir):
                out.append(dict(
                    utt_id=u.utterance_id, subset=u.subset, audio=u.audio_path,
                    num_samples=int(u.num_samples),
                    duration_ms=int(u.duration_ms),
                    transcript=u.transcript,
                    words=[dict(word=w.word, start_ms=w.start_ms,
                                end_ms=w.end_ms) for w in u.words]))
            if out:
                return out
            if source == "svstream":
                raise RuntimeError(f"svstream manifest empty for {subset}")
        except Exception:
            if source == "svstream":
                raise
    return load_subset_items(json_dir, subset)


def block_lengths(total_frames: int, tier: int) -> List[int]:
    """Contiguous blocks of ``tier`` frames from 0; last block is the tail."""
    if total_frames <= 0:
        return []
    n = int(math.ceil(total_frames / tier))
    lens = [tier] * (n - 1)
    lens.append(total_frames - tier * (n - 1))
    return lens


class LibriSpeechStreamDataset(Dataset):
    """One item = one utterance, one tier sampled for the current epoch."""

    def __init__(self, items: Sequence[dict], tokenizer: SpTokenizer,
                 frontend: StreamingFrontend, tier_choices: Sequence[int],
                 seed: int = 0, min_frames: int = 8, max_frames: int = 900,
                 fixed_tier: Optional[int] = None, epoch: int = 0,
                 dither: float = 0.0, target_case: str = "lower"):
        self.tokenizer = tokenizer
        self.frontend = frontend
        self.tiers = [int(t) for t in tier_choices]
        self.seed = int(seed)
        self.min_frames = int(min_frames)
        self.max_frames = int(max_frames)
        self.fixed_tier = fixed_tier
        self.epoch = int(epoch)
        self.dither = float(dither)
        self.target_case = target_case
        self.items: List[dict] = []
        self.rejected = dict(too_short=0, too_long=0, infeasible=0, empty=0)
        for it in items:
            ids = tokenizer.encode(norm_text(it["transcript"],
                                              lower=(self.target_case == "lower")))
            if not ids:
                self.rejected["empty"] += 1
                continue
            t_est = est_feat_frames(it["num_samples"])
            if t_est < self.min_frames:
                self.rejected["too_short"] += 1
                continue
            if t_est > self.max_frames:
                self.rejected["too_long"] += 1
                continue
            reps = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
            if len(ids) + reps > t_est:  # CTC infeasible
                self.rejected["infeasible"] += 1
                continue
            it = dict(it)
            it["targets"] = ids
            it["t_est"] = t_est
            self.items.append(it)
        self._frontend_dither = dither

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_fixed_tier(self, tier: Optional[int]) -> None:
        self.fixed_tier = tier

    def tier_for(self, idx: int) -> int:
        if self.fixed_tier is not None:
            return int(self.fixed_tier)
        rng = random.Random(f"{self.seed}:{self.epoch}:{self.items[idx]['utt_id']}")
        return int(rng.choice(self.tiers))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        import soundfile as sf
        it = self.items[idx]
        wav, sr = sf.read(it["audio"], dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            raise ValueError(f"{it['utt_id']}: sample rate {sr} != {SAMPLE_RATE}")
        feats = self.frontend.extract(wav)
        tier = self.tier_for(idx)
        blocks = block_lengths(feats.shape[0], tier)
        return dict(
            utt_id=it["utt_id"],
            subset=it["subset"],
            feats=torch.from_numpy(feats),
            feat_len=int(feats.shape[0]),
            targets=torch.tensor(it["targets"], dtype=torch.long),
            tier=int(tier),
            blocks=torch.tensor(blocks, dtype=torch.long),
            n_samples=int(wav.shape[0]),
            transcript=it["transcript"],
            words=it["words"],
        )


def collate_stream(batch: Sequence[dict]) -> dict:
    """Pad feats / block_lens / targets to the batch maximum."""
    b = len(batch)
    t_max = max(x["feat_len"] for x in batch)
    nb_max = max(len(x["blocks"]) for x in batch)
    u_max = max(int(x["targets"].numel()) for x in batch)
    feats = torch.zeros(b, t_max, FEAT_DIM, dtype=torch.float32)
    feat_lens = torch.zeros(b, dtype=torch.long)
    blocks = torch.zeros(b, nb_max, dtype=torch.long)
    targets = torch.zeros(b, u_max, dtype=torch.long)
    target_lens = torch.zeros(b, dtype=torch.long)
    tiers = torch.zeros(b, dtype=torch.long)
    for i, x in enumerate(batch):
        t = x["feat_len"]
        feats[i, :t] = x["feats"]
        feat_lens[i] = t
        nb = len(x["blocks"])
        blocks[i, :nb] = x["blocks"]
        u = int(x["targets"].numel())
        targets[i, :u] = x["targets"]
        target_lens[i] = u
        tiers[i] = x["tier"]
    return dict(
        feats=feats, feat_lens=feat_lens, block_lens=blocks,
        tier_frames=tiers, targets=targets, target_lens=target_lens,
        utt_ids=[x["utt_id"] for x in batch],
        subsets=[x["subset"] for x in batch],
        transcripts=[x["transcript"] for x in batch],
    )


class BucketBatchSampler:
    """Length-bucketed batches: shuffle, sort by frames (+jitter), chunk, shuffle."""

    def __init__(self, lengths: Sequence[int], batch_size: int, seed: int,
                 epoch: int = 0, drop_last: bool = False):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.drop_last = bool(drop_last)

    def __iter__(self):
        rng = random.Random(self.seed * 100003 + self.epoch)
        order = list(range(len(self.lengths)))
        rng.shuffle(order)
        order.sort(key=lambda i: self.lengths[i] * (1.0 + 0.15 * rng.random()))
        batches = [order[i:i + self.batch_size]
                   for i in range(0, len(order), self.batch_size)]
        if self.drop_last and len(batches[-1]) < self.batch_size:
            batches = batches[:-1]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        n = math.ceil(len(self.lengths) / self.batch_size)
        if self.drop_last:
            n = len(self.lengths) // self.batch_size
        return n


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def words_wer(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int]:
    """Levenshtein word errors and reference length."""
    if not ref:
        return len(hyp), 0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1], len(ref)


def normalize_hyp(text: str) -> List[str]:
    """Same convention as eval/lib/textnorm.py (D's WER scorer)."""
    text = text.upper().replace("-", " ").replace("/", " ")
    keep = []
    for ch in text:
        if ("A" <= ch <= "Z") or ch == " ":
            keep.append(ch)
    return "".join(keep).split()


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def build_stream_model(model_dir: str, device: str = "cpu",
                       dtype: torch.dtype = torch.float32,
                       verbose: bool = False, pos_offset: int = 4,
                       attention_mode: str = "causal",
                       history_multiplier: int = 2):
    """Load the pretrained model through Agent B's streaming wrapper."""
    model_path = os.path.join(ROOT, "model")
    if model_path not in sys.path:
        sys.path.insert(0, model_path)
    from streaming_sensevoice import load_streaming_sensevoice
    return load_streaming_sensevoice(
        model_dir, device=device, dtype=dtype, pos_offset=int(pos_offset),
        attention_mode=str(attention_mode),
        history_multiplier=int(history_multiplier), verbose=verbose)


def param_groups_report(sv) -> Dict[str, dict]:
    """Parameter inventory grouped by functional block."""
    groups: Dict[str, dict] = {}

    def bucket(name: str) -> str:
        if name.startswith("encoder.encoders0"):
            return "encoder.encoders0 (front, 560->512)"
        if name.startswith("encoder.encoders."):
            idx = int(name.split(".")[2])
            if idx < 5:
                return "encoder.encoders[0:5]"
            if idx >= 45:
                return "encoder.encoders[45:49]"
            return "encoder.encoders[5:45]"
        if name.startswith("encoder.tp_encoders."):
            return "encoder.tp_encoders (text-posterior, 20)"
        if name.startswith("encoder.after_norm"):
            return "encoder.after_norm"
        if name.startswith("encoder.tp_norm"):
            return "encoder.tp_norm"
        if name.startswith("ctc."):
            return "ctc.ctc_lo"
        if name.startswith("embed"):
            return "embed (task queries, removed)"
        return "other:" + name.split(".")[0]

    for name, p in sv.named_parameters():
        g = bucket(name)
        e = groups.setdefault(g, dict(params=0, trainable=0, tensors=0))
        e["params"] += p.numel()
        e["trainable"] += p.numel() if p.requires_grad else 0
        e["tensors"] += 1
    return groups


# ---------------------------------------------------------------------------
# checkpoint / seeding
# ---------------------------------------------------------------------------
def save_checkpoint(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ctc_objective(sv, logits: Tensor, out_lens: Tensor, targets: Tensor,
                  target_lens: Tensor) -> Tuple[Tensor, Tensor]:
    """Length-normalised CTC: sum(loss) / sum(target_lens + 1)."""
    loss_sum = sv.ctc_loss(logits, out_lens, targets, target_lens, reduction="sum")
    denom = (target_lens.to(torch.float32) + 1.0).sum()
    return loss_sum / denom.clamp(min=1.0), loss_sum.detach()


