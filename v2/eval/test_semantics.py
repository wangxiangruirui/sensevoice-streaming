"""Executable independent tests for v2 attention semantics.

Run with ``python3 eval/test_semantics.py``.  No model, checkpoint or GPU is
needed.  The tests cover the block-end perturbation witness, padding, short
tails, dynamic switching and history clipping.
"""
import json
from pathlib import Path

from reference_semantics import independent_allow_mask, expected_window_for_query


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run() -> dict:
    # G2 witness.  At the first query of [10, 15), the block-end value at 14
    # is visible.  G1's per-frame causal baseline must reject it.
    blocks = [5, 5, 5]
    bi = independent_allow_mask(blocks, history_multiplier=2, mode="bidirectional")
    ca = independent_allow_mask(blocks, history_multiplier=2, mode="causal")
    _assert(all(bi[10][key] for key in range(0, 15)), "G2 block-start window is incomplete")
    _assert(not any(bi[10][15:]), "G2 can see the next block")
    _assert(ca[10][10] and not ca[10][14], "G1 causal witness is wrong")

    # Short tail [10, 12) uses its nominal C=5 history and actual end=12.
    tail = independent_allow_mask(
        [5, 5, 2], history_multiplier=2, mode="bidirectional", tier_per_block=[5, 5, 5]
    )
    _assert(all(tail[10][key] for key in range(0, 12)), "short tail lower/upper bound is wrong")
    _assert(not any(tail[10][12:]), "short tail reads beyond actual end")

    # Padded rows are numerically safe and cannot leak into valid rows.
    padded = independent_allow_mask([5, 2], history_multiplier=2, padded_length=10)
    _assert(padded[8][8] and padded[9][9], "padded query safeguard missing")
    _assert(not any(padded[q][8] for q in range(7)), "padding leaks into valid queries")

    # A one-frame-over-window check.  Block 3 starts at 15 with k=1, so frame
    # 9 is outside and frame 10 is the first visible historical frame.
    over = independent_allow_mask([5, 5, 5, 5], history_multiplier=1)
    _assert(not over[15][9] and over[15][10], "history boundary is off by one")
    _assert(sum(over[15]) == 10, "future frame beyond block end is visible")

    # Dynamic large -> small -> large switch.  The current block's nominal C
    # controls only its own lower bound.
    dynamic = [5, 16, 5]
    tiers = [5, 16, 5]
    low, high = expected_window_for_query(dynamic, 5, 2, "bidirectional", tiers)
    _assert((low, high) == (0, 21), "large middle tier window is wrong")
    low, high = expected_window_for_query(dynamic, 21, 2, "bidirectional", tiers)
    _assert((low, high) == (11, 26), "small final tier window is wrong")

    return {
        "status": "pass",
        "cases": [
            "block_end_witness_g1_vs_g2",
            "short_tail_actual_end",
            "padding_isolation",
            "one_frame_history_boundary",
            "dynamic_large_small_large",
        ],
    }


if __name__ == "__main__":
    result = run()
    out = Path(__file__).with_name("out") / "semantic_tests.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
