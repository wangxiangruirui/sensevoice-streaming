"""Independent audit of online JSONL accuracy and block accounting.

The scorer is intentionally self-contained.  It does not import the project
WER, token mapping, online evaluator or model mask code.  It checks IDs,
block coverage, token timing arrays and computes a fresh edit-distance WER.
"""
import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


def normalize(text: str) -> List[str]:
    text = str(text or "")
    text = re.sub(r"<\|[^|<>]*\|>", " ", text)
    text = text.upper().replace("-", " ").replace("/", " ")
    text = re.sub(r"[^A-Z ]+", "", text)
    return text.split()


def edit_stats(reference: Sequence[str], hypothesis: Sequence[str]) -> dict:
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    op = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0], op[i][0] = i, "del"
    for j in range(1, m + 1):
        dp[0][j], op[0][j] = j, "ins"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = reference[i - 1] == hypothesis[j - 1]
            candidates = [
                (dp[i - 1][j - 1] + (0 if same else 1), "match" if same else "sub"),
                (dp[i - 1][j] + 1, "del"),
                (dp[i][j - 1] + 1, "ins"),
            ]
            dp[i][j], op[i][j] = min(candidates, key=lambda x: (x[0], {"match": 0, "sub": 1, "del": 2, "ins": 3}[x[1]]))
    i, j = n, m
    matches = substitutions = deletions = insertions = 0
    while i or j:
        kind = op[i][j]
        if kind in {"match", "sub"}:
            if kind == "match":
                matches += 1
            else:
                substitutions += 1
            i -= 1
            j -= 1
        elif kind == "del":
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    errors = substitutions + deletions + insertions
    return {
        "errors": errors,
        "matches": matches,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "ref_words": n,
        "hyp_words": m,
    }


def _read_jsonl(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _unique_index(rows: Iterable[dict], field: str) -> Tuple[Dict[str, dict], List[str]]:
    indexed: Dict[str, dict] = {}
    duplicates: List[str] = []
    for row in rows:
        key = str(row.get(field, ""))
        if key in indexed:
            duplicates.append(key)
        indexed[key] = row
    return indexed, duplicates


def audit_rows(online_rows: Sequence[dict], reference_rows: Sequence[dict]) -> dict:
    online, duplicate_online = _unique_index(online_rows, "utt_id")
    reference, duplicate_reference = _unique_index(reference_rows, "key")
    missing = sorted(set(reference) - set(online))
    extra = sorted(set(online) - set(reference))
    totals = {key: 0 for key in ("errors", "matches", "substitutions", "deletions", "insertions", "ref_words", "hyp_words")}
    same_hyp = same_tokens = 0
    block_failures: List[dict] = []
    timing_failures: List[dict] = []
    frame_totals: List[int] = []
    scored = 0
    for key in sorted(set(online) & set(reference)):
        row, ref_row = online[key], reference[key]
        ref_words = normalize(ref_row.get("ref", row.get("ref", "")))
        hyp_words = normalize(row.get("hyp", ""))
        stats = edit_stats(ref_words, hyp_words)
        for name in totals:
            totals[name] += stats[name]
        scored += 1
        if normalize(row.get("hyp", "")) == normalize(ref_row.get("hyp", "")):
            same_hyp += 1
        if row.get("tok_ids") == ref_row.get("tok_ids"):
            same_tokens += 1

        blocks = row.get("blocks", [])
        expected_start = 0
        n_frames = 0
        for idx, block in enumerate(blocks):
            start, end = int(block.get("start_sample", -1)), int(block.get("end_sample", -1))
            n_feat = int(block.get("n_feat", -1))
            if start != expected_start or end < start or n_feat < 0:
                block_failures.append({"utt_id": key, "block": idx, "reason": "non_contiguous_or_invalid", "block": block})
            expected_start = end
            n_frames += max(0, n_feat)
            finish = float(block.get("finish_ms", 0.0))
            audio_end = float(block.get("audio_end_ms", 0.0))
            if finish + 1e-3 < audio_end:
                timing_failures.append({"utt_id": key, "block": idx, "reason": "finish_before_audio_end"})
        if blocks and expected_start != int(row.get("n_samples", -1)):
            block_failures.append({"utt_id": key, "reason": "does_not_cover_audio", "last_end": expected_start, "n_samples": row.get("n_samples")})
        if n_frames != int(row.get("n_frames", n_frames)):
            block_failures.append({"utt_id": key, "reason": "frame_sum_mismatch", "sum": n_frames, "reported": row.get("n_frames")})
        frame_totals.append(n_frames)

        arrays = [row.get(name, []) for name in ("tok_ids", "tok_pieces", "tok_block", "tok_frame", "tok_commit_ms", "tok_finish_ms")]
        lengths = [len(x) for x in arrays]
        if len(set(lengths)) > 1:
            timing_failures.append({"utt_id": key, "reason": "token_array_length_mismatch", "lengths": lengths})
        for token_index, block_index in enumerate(row.get("tok_block", [])):
            if int(block_index) < 0 or int(block_index) >= len(blocks):
                timing_failures.append({"utt_id": key, "token": token_index, "reason": "token_block_out_of_range"})
                continue
            block = blocks[int(block_index)]
            commit = float(row.get("tok_commit_ms", [0])[token_index])
            finish = float(row.get("tok_finish_ms", [0])[token_index])
            if abs(commit - float(block.get("audio_end_ms", commit))) > 1.0:
                timing_failures.append({"utt_id": key, "token": token_index, "reason": "token_commit_not_block_end"})
            if finish + 1e-3 < commit:
                timing_failures.append({"utt_id": key, "token": token_index, "reason": "token_finish_before_commit"})

    totals["wer"] = totals["errors"] / totals["ref_words"] if totals["ref_words"] else None
    return {
        "n_online": len(online_rows),
        "n_reference": len(reference_rows),
        "n_scored": scored,
        "duplicate_online_ids": duplicate_online,
        "duplicate_reference_ids": duplicate_reference,
        "missing_online_ids": missing,
        "extra_online_ids": extra,
        "same_normalized_hypothesis": same_hyp,
        "same_token_ids": same_tokens,
        "frame_total_min": min(frame_totals) if frame_totals else None,
        "frame_total_max": max(frame_totals) if frame_totals else None,
        "block_failures": block_failures[:20],
        "timing_failures": timing_failures[:20],
        "n_block_failures": len(block_failures),
        "n_timing_failures": len(timing_failures),
        "wer": totals,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit_rows(_read_jsonl(args.online), _read_jsonl(args.reference))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
