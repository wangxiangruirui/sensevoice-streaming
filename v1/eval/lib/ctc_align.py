"""CTC Viterbi forced alignment: token sequence -> frame span per token."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def forced_align(log_probs: np.ndarray, tokens: Sequence[int],
                 blank: int = 0) -> List[Tuple[int, int, int]]:
    """Return [(token_id, first_frame, last_frame)] for each emitted token.

    Standard CTC topology over states [blank, y1, blank, y2, ..., blank];
    DP maximises the path probability; frames assigned to the state of y_l
    define that token's span.
    """
    t_max, _ = log_probs.shape
    y = list(tokens)
    n = len(y)
    if n == 0 or t_max == 0:
        return []
    s_max = 2 * n + 1
    neg = -1e30
    dp = np.full((t_max, s_max), neg, dtype=np.float64)
    back = np.zeros((t_max, s_max), dtype=np.int8)  # 0 stay, 1 from s-1, 2 from s-2

    dp[0, 0] = log_probs[0, blank]
    if n > 0:
        dp[0, 1] = log_probs[0, y[0]]

    for t in range(1, t_max):
        prev = dp[t - 1]
        cur = dp[t]
        # state s=0 (blank)
        cur[0] = prev[0] + log_probs[t, blank]
        for s in range(1, s_max):
            emit = blank if s % 2 == 0 else y[(s - 1) // 2]
            best = prev[s]
            arg = 0
            if prev[s - 1] > best:
                best, arg = prev[s - 1], 1
            if s >= 2:
                same = (s % 2 == 1) and y[(s - 1) // 2] == y[(s - 3) // 2]
                if not same and prev[s - 2] > best:
                    best, arg = prev[s - 2], 2
            if best <= neg / 2:
                cur[s] = neg
                back[t, s] = 0
            else:
                cur[s] = best + log_probs[t, emit]
                back[t, s] = arg

    # end state: last blank or last token state
    s = s_max - 1
    if n > 0 and dp[t_max - 1, s_max - 2] > dp[t_max - 1, s]:
        s = s_max - 2
    if dp[t_max - 1, s] <= neg / 2:
        return []
    spans = []
    t = t_max - 1
    while t >= 0:
        spans.append((s, t))
        if t > 0:
            s = s - int(back[t, s])
        t -= 1
    spans.reverse()
    out = []
    for l in range(n):
        frames = [t for (s, t) in spans if s == 2 * l + 1]
        if not frames:
            frames = [max(0, (l * t_max) // max(n, 1))]
        out.append((int(y[l]), frames[0], frames[-1]))
    return out
