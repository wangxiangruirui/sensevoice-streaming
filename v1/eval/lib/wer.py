"""Word-error-rate + alignment utilities (no external deps)."""
from __future__ import annotations

from typing import List, Tuple


def align(ref: List[str], hyp: List[str]) -> Tuple[int, int, int, List[Tuple[str, int, int]]]:
    """Levenshtein alignment with backtrace.

    Returns (sub, ins, del, ops) where ops is a list of
    ('match'|'sub'|'ins'|'del', ref_index, hyp_index) with -1 for the missing
    side.  Ties follow the conventional order match > sub > del > ins by
    prioritising exact matches during the backtrace.
    """
    n, m = len(ref), len(hyp)
    # dp[i][j] = edit distance between ref[:i] and hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                row[j] = prev[j - 1]
            else:
                row[j] = 1 + min(prev[j - 1], prev[j], row[j - 1])
    ops: List[Tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("match", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, -1))
            i -= 1
        else:
            ops.append(("ins", -1, j - 1))
            j -= 1
    ops.reverse()
    sub = sum(1 for op in ops if op[0] == "sub")
    ins = sum(1 for op in ops if op[0] == "ins")
    dele = sum(1 for op in ops if op[0] == "del")
    return sub, ins, dele, ops


def wer_stats(ref: List[str], hyp: List[str]) -> dict:
    sub, ins, dele, ops = align(ref, hyp)
    n = len(ref)
    return {
        "ref_len": n,
        "hyp_len": len(hyp),
        "sub": sub,
        "ins": ins,
        "del": dele,
        "errors": sub + ins + dele,
        "wer": (sub + ins + dele) / n if n else 0.0,
        "n_match": n - sub - dele,
        "ops": ops,
    }


def corpus_wer(pairs: List[Tuple[List[str], List[str]]]) -> dict:
    tot = {"ref_len": 0, "errors": 0, "sub": 0, "ins": 0, "del": 0}
    per_utt = []
    for ref, hyp in pairs:
        st = wer_stats(ref, hyp)
        per_utt.append(st["wer"])
        for k in tot:
            tot[k] += st[k]
    out = dict(tot)
    out["wer"] = tot["errors"] / tot["ref_len"] if tot["ref_len"] else 0.0
    out["sub_rate"] = tot["sub"] / tot["ref_len"] if tot["ref_len"] else 0.0
    out["ins_rate"] = tot["ins"] / tot["ref_len"] if tot["ref_len"] else 0.0
    out["del_rate"] = tot["del"] / tot["ref_len"] if tot["ref_len"] else 0.0
    out["n_utt"] = len(per_utt)
    if per_utt:
        per_utt_sorted = sorted(per_utt)
        out["utt_wer_mean"] = sum(per_utt) / len(per_utt)
        out["utt_wer_p50"] = per_utt_sorted[len(per_utt) // 2]
    return out
