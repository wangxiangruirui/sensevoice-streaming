"""Constants and schedules for the clean E24 continuation."""
import json
import math
import os
import random
from pathlib import Path
from statistics import mean

POLISH = os.environ.get("V3_POLISH") == "1"
V3 = Path(__file__).resolve().parents[1]
OUT = V3.parent / "runs/streaming"
BASE = OUT / "stage1"
E24 = BASE / "best_streaming_ctc.pt"
BASE_SELECTION = json.loads((BASE / "selection.json").read_text()) if POLISH else {}
E24_SHA = BASE_SELECTION.get("sha256")
FIRST = 24
UPDATES = 2197
STEPS = 8 * UPDATES
FULL = (26, 28, 30, 32)
AVERAGES = ("avg_tail3", "avg_top3", "avg_with_e24")


def polish_rate(step):
    assert 1 <= step <= STEPS
    if step <= 300:
        return 5e-6 + (2e-5 - 5e-6) * ((step - 1) / 299)
    phase = math.pi * (step - 301) / (STEPS - 301)
    return 1e-6 + (2e-5 - 1e-6) * (1 + math.cos(phase)) / 2


def rights(epoch_idx, seed):
    # Windows start at the first polish microbatch and span epoch boundaries.
    start = (epoch_idx - FIRST) * 2 * UPDATES
    stop = start + 2 * UPDATES
    seq = []
    for group in range(start // 300, (stop - 1) // 300 + 1):
        offset = group * 300
        epoch, cursor = divmod(offset, 2 * UPDATES)
        values = [0, 1, 2] * 100
        random.Random(f"{seed}:polish:{FIRST + epoch}:{cursor}").shuffle(values)
        seq.extend(values[max(0, start-offset):min(300, stop-offset)])
    return seq


def mean18(cells):
    scores = []
    for subset, n, words in (("dev-clean", 2703, 54402), ("dev-other", 2864, 50948)):
        for c in (5, 6, 7, 9, 11, 16):
            for r in range(3):
                row = cells[f"{subset}_c{c}_r{r}"]
                assert (row["utts"], row["words"]) == (n, words)
                wer = 100 * row["errors"] / words
                assert math.isclose(wer, row["wer"])
                if c in (5, 11, 16):
                    scores.append(wer)
    assert len(cells) == 36
    return mean(scores)


def average_groups(scores):
    top = sorted(FULL, key=lambda e: (scores[f"e{e}"], e))
    return dict(avg_tail3=[30, 31, 32], avg_top3=top[:3], avg_with_e24=[24, *top[:2]])


def winner(scores):
    return min(scores, key=lambda label: (scores[label], label != "e24"))
