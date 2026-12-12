"""Reproducible dynamic block planner.

Block length ``C`` is *the duration of newly arriving original audio*.  The
first version samples ``C`` from 60 ms * k for k = 5..16 (i.e. 300..960 ms).
Fixed evaluation uses 300 / 660 / 960 ms.

Every recording has exactly one block length for the whole sentence: the value
is derived deterministically from ``(recording_id, epoch, seed)`` so an epoch
can be regenerated bit for bit.  A separate, explicitly recorded experiment
switches block length inside a sentence (``plan_blocks_varying``).

Block boundaries are expressed in *original sample indices* (16 kHz), as
half-open intervals ``[start_sample, end_sample)``.
"""
from __future__ import annotations

import bisect
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from . import const
from .manifest import Utterance, Word, ms_to_sample

#: k = 5..16 -> 300, 360, ..., 960 ms.  This is the sampling range of v1.
BLOCK_MS_RANGE = tuple(60 * k for k in range(5, 17))
BLOCK_MS_CHOICES = BLOCK_MS_RANGE
#: fixed evaluation block lengths
EVAL_BLOCK_MS = (300, 660, 960)
#: default block length of the three-way alignment check
ALIGN_BLOCK_MS = 660


def block_ms_to_samples(block_ms: int, sample_rate: int = const.SAMPLE_RATE) -> int:
    if block_ms <= 0:
        raise ValueError("block_ms must be positive, got %r" % (block_ms,))
    return int(block_ms) * sample_rate // 1000


def _hash_unit(recording_id: str, epoch: int, seed: int, tag: str = "") -> float:
    """Deterministic uniform value in [0, 1) from (recording, epoch, seed, tag)."""
    key = "%s|%d|%d|%s" % (recording_id, int(epoch), int(seed), tag)
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") / float(1 << 64)


def choose_block_ms(recording_id: str, epoch: int = 0, seed: int = 0,
                    choices: Sequence[int] = BLOCK_MS_CHOICES) -> int:
    """Pick the block length (ms) of one recording for one epoch.

    Same ``(recording_id, epoch, seed)`` always yields the same value, so a
    training run is reproducible from the seed alone.
    """
    u = _hash_unit(recording_id, epoch, seed, tag="block_ms")
    idx = min(int(u * len(choices)), len(choices) - 1)
    return int(choices[idx])


# ----------------------------------------------------------------------- block
@dataclass(frozen=True)
class Block:
    """One block of the streaming timeline, in original sample indices."""

    index: int
    start_sample: int
    end_sample: int
    is_first: bool
    is_last: bool
    block_ms: int
    sample_rate: int = const.SAMPLE_RATE

    # ------------------------------------------------------------- geometry
    @property
    def n_new_samples(self) -> int:
        return self.end_sample - self.start_sample

    @property
    def nominal_samples(self) -> int:
        """Nominal block length in samples (differs for the tail block)."""
        return block_ms_to_samples(self.block_ms, self.sample_rate)

    @property
    def is_short_tail(self) -> bool:
        """True for an end block shorter than the selected block length."""
        return self.is_last and self.n_new_samples < self.nominal_samples

    @property
    def start_ms(self) -> float:
        return self.start_sample * 1000.0 / self.sample_rate

    @property
    def end_ms(self) -> float:
        return self.end_sample * 1000.0 / self.sample_rate

    def as_dict(self) -> Dict[str, object]:
        return {
            "index": self.index,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "n_new_samples": self.n_new_samples,
            "start_ms": round(self.start_ms, 3),
            "end_ms": round(self.end_ms, 3),
            "block_ms": self.block_ms,
            "is_first": self.is_first,
            "is_last": self.is_last,
            "is_short_tail": self.is_short_tail,
        }


@dataclass(frozen=True)
class WordAssignment:
    """A word attributed to exactly one block, by its *end* boundary."""

    word_index: int
    word: str
    start_ms: int
    end_ms: int
    start_sample: int
    end_sample: int
    owner_block: int
    #: block index the word *started* in (differs for cross-block words)
    start_block: int
    crosses_block: bool

    def as_dict(self) -> Dict[str, object]:
        return {
            "word_index": self.word_index,
            "word": self.word,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "owner_block": self.owner_block,
            "start_block": self.start_block,
            "crosses_block": self.crosses_block,
        }


@dataclass(frozen=True)
class BlockPlan:
    """A complete, deterministic block plan for one recording."""

    recording_id: str
    num_samples: int
    block_ms: int
    seed: int
    epoch: int
    blocks: Tuple[Block, ...]
    words: Tuple[WordAssignment, ...]
    sample_rate: int = const.SAMPLE_RATE

    # -------------------------------------------------------------- helpers
    @property
    def boundaries(self) -> List[int]:
        bs = [b.start_sample for b in self.blocks]
        bs.append(self.blocks[-1].end_sample)
        return bs

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    def covering_samples(self) -> int:
        return sum(b.n_new_samples for b in self.blocks)

    def words_in_block(self, block_index: int) -> List[WordAssignment]:
        """Words *completed* in this block (attribution by word end)."""
        return [w for w in self.words if w.owner_block == block_index]

    def words_completed_per_block(self) -> List[List[int]]:
        """Word indices completed in each block, in order, each word once."""
        per: List[List[int]] = [[] for _ in self.blocks]
        for w in self.words:
            per[w.owner_block].append(w.word_index)
        return per

    def cross_block_words(self) -> List[WordAssignment]:
        return [w for w in self.words if w.crosses_block]

    def empty_blocks(self) -> List[int]:
        """Block indices in which no word ends (no word completion)."""
        return [b.index for b in self.blocks if not self.words_in_block(b.index)]

    def as_dict(self) -> Dict[str, object]:
        return {
            "recording_id": self.recording_id,
            "num_samples": self.num_samples,
            "sample_rate": self.sample_rate,
            "block_ms": self.block_ms,
            "block_samples": block_ms_to_samples(self.block_ms, self.sample_rate),
            "seed": self.seed,
            "epoch": self.epoch,
            "n_blocks": self.n_blocks,
            "blocks": [b.as_dict() for b in self.blocks],
            "words": [w.as_dict() for w in self.words],
            "words_completed_per_block": self.words_completed_per_block(),
            "cross_block_word_indices": [w.word_index for w in self.cross_block_words()],
            "blocks_without_word_end": self.empty_blocks(),
        }


# ------------------------------------------------------------------- planning
def _assign_words(num_samples: int, boundaries: Sequence[int],
                  words: Sequence[Word], sample_rate: int) -> Tuple[WordAssignment, ...]:
    """Attribute each word to the block that contains its *end* sample."""
    n_blocks = len(boundaries) - 1
    out: List[WordAssignment] = []
    for wi, w in enumerate(words):
        ws = min(max(ms_to_sample(w.start_ms, sample_rate), 0), num_samples)
        we = min(max(ms_to_sample(w.end_ms, sample_rate), 0), num_samples)
        if we < ws:
            we = ws
        # owner: largest b with boundaries[b] <= we, clamped into range
        owner = bisect.bisect_right(boundaries, we) - 1
        if owner >= n_blocks:
            owner = n_blocks - 1
        if owner < 0:
            owner = 0
        start_block = bisect.bisect_right(boundaries, ws) - 1
        if start_block >= n_blocks:
            start_block = n_blocks - 1
        if start_block < 0:
            start_block = 0
        out.append(WordAssignment(
            word_index=wi,
            word=w.word,
            start_ms=w.start_ms,
            end_ms=w.end_ms,
            start_sample=ws,
            end_sample=we,
            owner_block=owner,
            start_block=start_block,
            crosses_block=(start_block != owner),
        ))
    return tuple(out)


def _boundaries(num_samples: int, block_samples: int) -> List[int]:
    if num_samples <= 0:
        raise ValueError("num_samples must be positive, got %r" % (num_samples,))
    bounds = list(range(0, num_samples, block_samples))
    bounds.append(num_samples)
    return bounds


def plan_blocks(num_samples: int, block_ms: int, words: Sequence[Word] = (),
                recording_id: str = "", seed: int = 0, epoch: int = 0,
                sample_rate: int = const.SAMPLE_RATE) -> BlockPlan:
    """Build the block plan of one recording.

    Boundaries start at 0 and advance by ``block_ms``; the final block is the
    remainder, so a short tail block is produced whenever the duration is not an
    exact multiple of the block length.
    """
    block_samples = block_ms_to_samples(block_ms, sample_rate)
    bounds = _boundaries(num_samples, block_samples)
    blocks: List[Block] = []
    for i in range(len(bounds) - 1):
        blocks.append(Block(
            index=i,
            start_sample=bounds[i],
            end_sample=bounds[i + 1],
            is_first=(i == 0),
            is_last=(i == len(bounds) - 2),
            block_ms=block_ms,
            sample_rate=sample_rate,
        ))
    assignments = _assign_words(num_samples, bounds, words, sample_rate)
    return BlockPlan(
        recording_id=recording_id,
        num_samples=num_samples,
        block_ms=block_ms,
        seed=seed,
        epoch=epoch,
        blocks=tuple(blocks),
        words=assignments,
        sample_rate=sample_rate,
    )


def plan_for_utterance(utt: Utterance, epoch: int = 0, seed: int = 0,
                       block_ms: Optional[int] = None) -> BlockPlan:
    """Plan one utterance, choosing the block length when it is not given."""
    if block_ms is None:
        block_ms = choose_block_ms(utt.recording_id, epoch=epoch, seed=seed)
    return plan_blocks(
        num_samples=utt.num_samples,
        block_ms=block_ms,
        words=utt.words,
        recording_id=utt.recording_id,
        seed=seed,
        epoch=epoch,
        sample_rate=utt.sample_rate,
    )


def plan_blocks_varying(num_samples: int, block_ms_per_block: Sequence[int],
                        words: Sequence[Word] = (), recording_id: str = "",
                        seed: int = 0, epoch: int = 0,
                        sample_rate: int = const.SAMPLE_RATE) -> BlockPlan:
    """Plan with a block length that changes *inside* one sentence.

    This is the explicit "switch length mid-sentence" experiment; it is kept
    separate from :func:`plan_blocks` so the default path stays single-valued.
    Truncated to ``num_samples``.
    """
    bounds = [0]
    for ms in block_ms_per_block:
        nxt = bounds[-1] + block_ms_to_samples(ms, sample_rate)
        if nxt >= num_samples:
            break
        bounds.append(nxt)
    bounds.append(num_samples)
    blocks: List[Block] = []
    for i in range(len(bounds) - 1):
        ms = int(block_ms_per_block[min(i, len(block_ms_per_block) - 1)])
        blocks.append(Block(
            index=i,
            start_sample=bounds[i],
            end_sample=bounds[i + 1],
            is_first=(i == 0),
            is_last=(i == len(bounds) - 2),
            block_ms=ms,
            sample_rate=sample_rate,
        ))
    assignments = _assign_words(num_samples, bounds, words, sample_rate)
    return BlockPlan(
        recording_id=recording_id,
        num_samples=num_samples,
        block_ms=int(block_ms_per_block[0]),
        seed=seed,
        epoch=epoch,
        blocks=tuple(blocks),
        words=assignments,
        sample_rate=sample_rate,
    )


def eval_plan(num_samples: int, block_ms: int, words: Sequence[Word] = (),
              recording_id: str = "", sample_rate: int = const.SAMPLE_RATE) -> BlockPlan:
    """Plan with a fixed evaluation block length (300 / 660 / 960 ms)."""
    if block_ms not in EVAL_BLOCK_MS:
        raise ValueError("evaluation block length must be one of %r, got %r"
                         % (EVAL_BLOCK_MS, block_ms))
    return plan_blocks(num_samples, block_ms, words=words,
                       recording_id=recording_id, sample_rate=sample_rate)
