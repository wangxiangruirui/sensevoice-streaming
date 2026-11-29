"""Reader for the full LibriSpeech word-timestamp manifests (timestamp-v1).

One JSON file per LibriSpeech subset, top level is an object whose ``utterances``
key holds a list of records.  Each record keeps, per the project brief:

    utterance_id, audio (relative path), transcript (original case),
    sample_rate, num_samples, duration_ms, and ``words`` with millisecond
    ``start_ms`` / ``end_ms`` boundaries.

This module is deliberately independent from the old ``librispeech-mfa-pilot``
reader: that one consumed line-delimited JSON (one record per line) while the
full set is a single JSON object with a nested ``utterances`` list, and the
field names differ (``audio`` vs ``wav``, ``words`` as dicts vs lists).  Only
the full-set layout is supported here.
"""
from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from . import const


# --------------------------------------------------------------------- models
@dataclass(frozen=True)
class Word:
    """One word with its millisecond boundaries in the *original* recording."""

    word: str
    start_ms: int
    end_ms: int

    @property
    def start_sample(self) -> int:
        return ms_to_sample(self.start_ms)

    @property
    def end_sample(self) -> int:
        return ms_to_sample(self.end_ms)

    def as_list(self) -> List[object]:
        return [self.word, self.start_ms, self.end_ms]


@dataclass(frozen=True)
class Utterance:
    """One LibriSpeech utterance, i.e. one indivisible recording."""

    utterance_id: str
    subset: str
    audio: str                  # path relative to AUDIO_ROOT
    audio_path: str             # absolute path on the cluster
    transcript: str             # original LibriSpeech transcript, upper case
    sample_rate: int
    num_samples: int
    duration_ms: int
    speaker_id: str
    chapter_id: str
    utterance_index: int
    words: Tuple[Word, ...]

    # ------------------------------------------------------------- helpers
    @property
    def recording_id(self) -> str:
        """Recording identifier used to seed block plans.

        For LibriSpeech one FLAC file *is* one utterance, so the recording id is
        the utterance id.
        """
        return self.utterance_id

    @property
    def num_frames_total(self) -> int:
        """Number of fbank frames of the whole recording (snip_edges=True)."""
        n = self.num_samples
        if n < const.FRAME_LEN:
            return 0
        return (n - const.FRAME_LEN) // const.FRAME_SHIFT + 1

    @property
    def num_lfr_frames_total(self) -> int:
        """Number of LFR frames of the whole recording."""
        t = self.num_frames_total
        if t <= 0:
            return 0
        return -((-t) // const.LFR_N)  # ceil(t / lfr_n)

    def words_as_lists(self) -> List[List[object]]:
        return [w.as_list() for w in self.words]

    def to_dict(self, with_words: bool = True) -> Dict[str, object]:
        d = {
            "utterance_id": self.utterance_id,
            "subset": self.subset,
            "audio": self.audio,
            "audio_path": self.audio_path,
            "transcript": self.transcript,
            "sample_rate": self.sample_rate,
            "num_samples": self.num_samples,
            "duration_ms": self.duration_ms,
            "speaker_id": self.speaker_id,
            "chapter_id": self.chapter_id,
            "utterance_index": self.utterance_index,
        }
        if with_words:
            d["words"] = self.words_as_lists()
        return d


def ms_to_sample(ms: int, sample_rate: int = const.SAMPLE_RATE) -> int:
    """Convert a millisecond boundary to a sample index (16 kHz -> exact)."""
    return int(ms) * sample_rate // 1000


def sample_to_ms(sample: int, sample_rate: int = const.SAMPLE_RATE) -> float:
    return float(sample) * 1000.0 / sample_rate


# ------------------------------------------------------------------- reading
def json_path(subset: str) -> str:
    return os.path.join(const.TIMESTAMP_JSON_DIR, subset + ".json")


def _build_utterance(rec: dict, subset: str) -> Utterance:
    words = tuple(
        Word(word=w["word"],
             start_ms=int(w["start_ms"]),
             end_ms=int(w["end_ms"]))
        for w in rec.get("words", [])
    )
    audio = rec["audio"]
    return Utterance(
        utterance_id=rec["utterance_id"],
        subset=rec.get("subset", subset),
        audio=audio,
        audio_path=os.path.join(const.AUDIO_ROOT, audio),
        transcript=rec["transcript"],
        sample_rate=int(rec["sample_rate"]),
        num_samples=int(rec["num_samples"]),
        duration_ms=int(rec["duration_ms"]),
        speaker_id=str(rec.get("speaker_id", "")),
        chapter_id=str(rec.get("chapter_id", "")),
        utterance_index=int(rec.get("utterance_index", 0)),
        words=words,
    )


def load_split_raw(subset: str, json_dir: Optional[str] = None) -> dict:
    """Load the raw JSON object of one subset (top-level dict)."""
    path = os.path.join(json_dir, subset + ".json") if json_dir else json_path(subset)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def iter_split(subset: str, json_dir: Optional[str] = None) -> Iterator[Utterance]:
    """Yield every utterance of one subset (streams the underlying list)."""
    raw = load_split_raw(subset, json_dir)
    if not isinstance(raw, dict) or "utterances" not in raw:
        raise ValueError(
            "%s: expected a JSON object with an 'utterances' key (full "
            "timestamp-v1 layout), got %r" % (json_path(subset), type(raw))
        )
    for rec in raw["utterances"]:
        yield _build_utterance(rec, subset)


def load_split(subset: str, json_dir: Optional[str] = None) -> List[Utterance]:
    return list(iter_split(subset, json_dir))


def iter_all(split: str) -> Iterator[Utterance]:
    """Yield every utterance of ``split`` in ('train', 'dev', 'test')."""
    for subset in const.SPLITS[split]:
        for utt in iter_split(subset):
            yield utt


def split_counts(subsets: Optional[Sequence[str]] = None) -> Dict[str, int]:
    """Count utterances per subset using the cheap ``counts`` field + a check."""
    subsets = subsets or (
        const.TRAIN_SUBSETS + const.DEV_SUBSETS + const.TEST_SUBSETS
    )
    out = {}
    for subset in subsets:
        raw = load_split_raw(subset)
        n_list = len(raw["utterances"])
        n_field = (raw.get("counts") or {}).get("utterances")
        out[subset] = n_list
        if n_field is not None and int(n_field) != n_list:
            raise ValueError(
                "%s: counts.utterances=%s disagrees with len(utterances)=%d"
                % (subset, n_field, n_list)
            )
    return out


def find_utterance(utterance_id: str) -> Utterance:
    """Look one utterance up by id (searches the subset encoded in the id)."""
    for subset in (const.TRAIN_SUBSETS + const.DEV_SUBSETS + const.TEST_SUBSETS):
        for utt in iter_split(subset):
            if utt.utterance_id == utterance_id:
                return utt
    raise KeyError(utterance_id)


# -------------------------------------------------------------------- audio
def read_audio(path: str, sample_rate: int = const.SAMPLE_RATE):
    """Decode a FLAC/ WAV file to a mono float32 numpy array at ``sample_rate``.

    Returns ``(wave, sr)``.  Prefers soundfile; falls back to torchaudio.
    """
    import numpy as np

    try:
        import soundfile as sf
        wave, sr = sf.read(path, dtype="float32", always_2d=False)
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != sample_rate:
            raise ValueError(
                "%s: sample rate %d != %d, resampling is not implemented"
                % (path, sr, sample_rate)
            )
        return np.ascontiguousarray(wave, dtype=np.float32), sr
    except ImportError:
        pass

    import torch  # local import; only needed on the fallback path
    import torchaudio

    t, sr = torchaudio.load(path)
    if t.size(0) > 1:
        t = t.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        raise ValueError(
            "%s: sample rate %d != %d, resampling is not implemented"
            % (path, sr, sample_rate)
        )
    return np.ascontiguousarray(t[0].numpy(), dtype=np.float32), sr


def read_utterance_audio(utt: Utterance, sample_rate: int = const.SAMPLE_RATE):
    return read_audio(utt.audio_path, sample_rate=sample_rate)


# ------------------------------------------------------------------ writers
def write_manifest_jsonl(subsets: Sequence[str], out_path: str,
                         limit: Optional[int] = None) -> int:
    """Write a flat JSONL manifest (one utterance per line).

    This is the file every downstream agent (B/C/D) should read instead of the
    multi-hundred-megabyte source JSONs.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n = 0
    with io.open(out_path, "w", encoding="utf-8") as fh:
        for subset in subsets:
            for utt in iter_split(subset):
                fh.write(json.dumps(utt.to_dict(), ensure_ascii=False) + "\n")
                n += 1
                if limit is not None and n >= limit:
                    return n
    return n


def read_manifest_jsonl(path: str) -> Iterator[Utterance]:
    """Read back a JSONL manifest written by :func:`write_manifest_jsonl`."""
    with io.open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            words = tuple(Word(word=w[0], start_ms=int(w[1]), end_ms=int(w[2]))
                          for w in rec.get("words", []))
            yield Utterance(
                utterance_id=rec["utterance_id"],
                subset=rec["subset"],
                audio=rec["audio"],
                audio_path=rec["audio_path"],
                transcript=rec["transcript"],
                sample_rate=int(rec["sample_rate"]),
                num_samples=int(rec["num_samples"]),
                duration_ms=int(rec["duration_ms"]),
                speaker_id=rec.get("speaker_id", ""),
                chapter_id=rec.get("chapter_id", ""),
                utterance_index=int(rec.get("utterance_index", 0)),
                words=words,
            )
