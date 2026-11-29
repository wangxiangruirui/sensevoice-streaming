"""Independent semantic reference for chunk attention visibility.

This module deliberately does not import the model implementation.  It uses
the half-open frame convention from the experiment brief and returns a dense
boolean mask suitable for small semantic tests.
"""
from typing import Iterable, List, Optional, Sequence, Tuple


def _positive_blocks(block_lens: Sequence[int]) -> List[Tuple[int, int]]:
    """Return contiguous ``[start, end)`` blocks, dropping zero padding."""
    blocks: List[Tuple[int, int]] = []
    cursor = 0
    for raw in block_lens:
        length = int(raw)
        if length < 0:
            raise ValueError("block lengths must be non-negative")
        if length:
            blocks.append((cursor, cursor + length))
            cursor += length
    return blocks


def visibility_windows(
    block_lens: Sequence[int],
    history_multiplier: int,
    mode: str = "bidirectional",
    tier_per_block: Optional[Sequence[int]] = None,
) -> List[Tuple[int, int, int, int]]:
    """Return one ``(query, lower, upper, block_index)`` row per frame.

    ``upper`` is exclusive.  In bidirectional mode every query in a block
    sees the complete currently submitted block.  In causal mode the upper
    bound is the query's own next frame.  The history is measured using the
    nominal block length selected for that query's block.
    """
    if history_multiplier < 0:
        raise ValueError("history_multiplier must be non-negative")
    blocks = _positive_blocks(block_lens)
    if tier_per_block is None:
        tiers = [end - start for start, end in blocks]
    else:
        tiers = [int(v) for v in tier_per_block]
        if len(tiers) != len(blocks):
            raise ValueError("tier_per_block must match the number of non-empty blocks")
        if any(v <= 0 for v in tiers):
            raise ValueError("per-block tiers must be positive")

    if mode == "block_bidirectional":
        mode = "bidirectional"
    if mode not in {"bidirectional", "causal"}:
        raise ValueError("mode must be 'bidirectional' or 'causal'")
    rows: List[Tuple[int, int, int, int]] = []
    for block_index, ((start, end), tier) in enumerate(zip(blocks, tiers)):
        lower = max(0, start - history_multiplier * tier)
        for query in range(start, end):
            upper = end if mode == "bidirectional" else query + 1
            rows.append((query, lower, upper, block_index))
    return rows


def independent_allow_mask(
    block_lens: Sequence[int],
    history_multiplier: int,
    mode: str = "bidirectional",
    tier_per_block: Optional[Sequence[int]] = None,
    padded_length: Optional[int] = None,
) -> List[List[bool]]:
    """Build a dense mask without relying on tensor/model helpers.

    Valid rows and columns follow the covered frame count.  Padded query rows
    receive only their own padded key, matching the numerical safeguard used
    by softmax implementations.  Callers should mask padded outputs after the
    layer.  ``padded_length`` is useful for testing batch padding.
    """
    rows = visibility_windows(block_lens, history_multiplier, mode, tier_per_block)
    valid_length = sum(int(v) for v in block_lens)
    total = valid_length if padded_length is None else int(padded_length)
    if total < valid_length:
        raise ValueError("padded_length cannot be smaller than valid frames")
    mask = [[False for _ in range(total)] for _ in range(total)]
    for query, lower, upper, _ in rows:
        for key in range(lower, upper):
            mask[query][key] = True
    for query in range(valid_length, total):
        mask[query][query] = True
    return mask


def expected_window_for_query(
    block_lens: Sequence[int],
    query: int,
    history_multiplier: int,
    mode: str = "bidirectional",
    tier_per_block: Optional[Sequence[int]] = None,
) -> Tuple[int, int]:
    """Return ``[lower, upper)`` for one valid query frame."""
    rows = visibility_windows(block_lens, history_multiplier, mode, tier_per_block)
    for frame, lower, upper, _ in rows:
        if frame == query:
            return lower, upper
    raise ValueError("query is outside the valid frame range")
