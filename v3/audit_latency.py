"""Independent latency audit for recorded online timing traces.

The script recomputes the audio-clock queue from per-block feature and forward
times, checks token commit/finish events, and optionally estimates whole-word
confirmation from SentencePiece pieces plus word timestamps.  GPU event timing
must be recorded by the producer.  This audit does not infer GPU synchronization
from wall-clock JSON fields.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from audit_online import edit_stats, normalize


def percentile(values: Sequence[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    values = sorted(float(x) for x in values)
    index = min(len(values) - 1, max(0, int(round(fraction * (len(values) - 1)))))
    return values[index]


def _word_spans(pieces: Sequence[str]) -> List[Tuple[str, List[int]]]:
    words: List[Tuple[str, List[int]]] = []
    current = ""
    current_indices: List[int] = []
    for index, raw_piece in enumerate(pieces):
        piece = str(raw_piece)
        if piece.startswith("▁"):
            if current:
                words.append((current, current_indices))
            current = piece[1:]
            current_indices = [index]
        else:
            current += piece
            current_indices.append(index)
    if current:
        words.append((current, current_indices))
    return words


def _timestamp_index(path: Optional[Path], subset: str) -> Dict[str, dict]:
    if path is None:
        return {}
    source = path / f"{subset}.json" if path.is_dir() else path
    payload = json.loads(source.read_text(encoding="utf-8"))
    return {str(row["utterance_id"]): row for row in payload.get("utterances", [])}


def recompute_blocks(row: dict) -> Tuple[List[float], List[dict]]:
    previous_finish = 0.0
    recomputed: List[float] = []
    failures: List[dict] = []
    for index, block in enumerate(row.get("blocks", [])):
        audio_end = float(block.get("audio_end_ms", 0.0))
        feature_ms = float(block.get("feat_ms", 0.0))
        forward_ms = float(block.get("fwd_ms", 0.0))
        start = max(audio_end, previous_finish)
        finish = start + feature_ms + forward_ms
        recomputed.append(finish)
        if abs(float(block.get("start_ms", start)) - start) > 1.5 or abs(float(block.get("finish_ms", finish)) - finish) > 1.5:
            failures.append({"block": index, "reason": "stored_timeline_diff", "expected_start": start, "stored_start": block.get("start_ms"), "expected_finish": finish, "stored_finish": block.get("finish_ms")})
        previous_finish = finish
    return recomputed, failures


def word_confirmation(row: dict, timestamp_row: Optional[dict]) -> List[dict]:
    if not timestamp_row or not row.get("tok_pieces"):
        return []
    predicted = _word_spans(row["tok_pieces"])
    predicted_words = [normalize(word)[0] for word, _ in predicted if normalize(word)]
    reference_words = []
    for word in timestamp_row.get("words", []):
        reference_words.extend(normalize(word.get("word", "")))
    alignment = edit_stats(reference_words, predicted_words)
    # Reconstruct deterministic match pairs using the same minimum-cost tie
    # policy as edit_stats, while retaining predicted word index.
    n, m = len(reference_words), len(predicted_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    kind = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0], kind[i][0] = i, "del"
    for j in range(1, m + 1):
        dp[0][j], kind[0][j] = j, "ins"
    priority = {"match": 0, "sub": 1, "del": 2, "ins": 3}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = reference_words[i - 1] == predicted_words[j - 1]
            options = [(dp[i - 1][j - 1] + (0 if same else 1), "match" if same else "sub"), (dp[i - 1][j] + 1, "del"), (dp[i][j - 1] + 1, "ins")]
            dp[i][j], kind[i][j] = min(options, key=lambda x: (x[0], priority[x[1]]))
    matches: List[Tuple[int, int]] = []
    i, j = n, m
    while i or j:
        op = kind[i][j]
        if op in {"match", "sub"}:
            if op == "match":
                matches.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == "del":
            i -= 1
        else:
            j -= 1
    confirmations = []
    finish_times = row.get("tok_finish_ms", [])
    commit_times = row.get("tok_commit_ms", [])
    blocks = row.get("blocks", [])
    for ref_index, pred_index in reversed(matches):
        token_indices = predicted[pred_index][1]
        if not token_indices or token_indices[-1] >= len(finish_times):
            continue
        token = token_indices[-1]
        finish = float(finish_times[token])
        commit = float(commit_times[token])
        ref_end = float(timestamp_row["words"][ref_index]["end_ms"])
        block_index = int(row.get("tok_block", [0])[token])
        confirmations.append({"ref_word": reference_words[ref_index], "ref_end_ms": ref_end, "token": token, "block": block_index, "commit_ms": commit, "finish_ms": finish, "audio_wait_ms": commit - ref_end, "confirm_latency_ms": finish - ref_end})
    return list(reversed(confirmations))


def audit(rows: Sequence[dict], timestamps: Optional[Path]) -> dict:
    block_failures = []
    token_failures = []
    confirms: List[dict] = []
    gpu_timing_rows = 0
    timestamp_cache: Dict[str, Dict[str, dict]] = {}
    for row in rows:
        _, failures = recompute_blocks(row)
        block_failures.extend({"utt_id": row.get("utt_id"), **failure} for failure in failures)
        if row.get("gpu_events") or any("cuda" in str(block).lower() for block in row.get("blocks", [])):
            gpu_timing_rows += 1
        for index, finish in enumerate(row.get("tok_finish_ms", [])):
            commit = float(row.get("tok_commit_ms", [0.0] * len(row.get("tok_finish_ms", [])))[index])
            if float(finish) + 1e-3 < commit:
                token_failures.append({"utt_id": row.get("utt_id"), "token": index, "reason": "finish_before_commit"})
        subset = str(row.get("subset", ""))
        if timestamps and subset not in timestamp_cache:
            timestamp_cache[subset] = _timestamp_index(timestamps, subset)
        tsd = timestamp_cache.get(subset, {})
        confirms.extend(word_confirmation(row, tsd.get(str(row.get("utt_id")))))
    confirm_times = [float(x["confirm_latency_ms"]) for x in confirms]
    wait_times = [float(x["audio_wait_ms"]) for x in confirms]
    return {
        "n_utterances": len(rows),
        "n_word_confirmations": len(confirms),
        "word_confirmation_ms": {"median": percentile(confirm_times, 0.5), "p90": percentile(confirm_times, 0.9), "p99": percentile(confirm_times, 0.99)},
        "audio_wait_ms": {"median": percentile(wait_times, 0.5), "p90": percentile(wait_times, 0.9), "p99": percentile(wait_times, 0.99)},
        "n_timeline_failures": len(block_failures),
        "timeline_failures": block_failures[:20],
        "n_token_timing_failures": len(token_failures),
        "token_timing_failures": token_failures[:20],
        "n_rows_with_explicit_gpu_timing": gpu_timing_rows,
        "timing_scope": "audio clock plus recorded feature/forward durations, queue included; network excluded",
        "word_confirmation_requires_timestamps": timestamps is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--timestamps", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.online.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    result = audit(rows, args.timestamps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
