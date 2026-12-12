"""Map CTC token ids to SentencePiece pieces and to word spans."""
from __future__ import annotations

from typing import List, Sequence, Tuple


def token_pieces(tokenizer, ids: Sequence[int]) -> List[str]:
    sp = None
    for attr in ("tokenizer", "sp", "sp_model", "model"):
        cand = getattr(tokenizer, attr, None)
        if cand is not None and hasattr(cand, "id_to_piece"):
            sp = cand
            break
    if sp is not None:
        out = []
        for i in ids:
            try:
                out.append(sp.id_to_piece(int(i)))
            except Exception:
                out.append(tokenizer.decode([int(i)]))
        return out
    return [tokenizer.decode([int(i)]) for i in ids]


def words_with_token_spans(pieces: Sequence[str]) -> List[Tuple[str, List[int]]]:
    """Group pieces into words; Returns [(word, [piece indices])].

    SentencePiece marks a word start with U+2581.  A bare U+2581 piece is kept
    as a word boundary and contributes no characters.
    """
    words: List[Tuple[str, List[int]]] = []
    cur, cur_ids = "", []
    for i, p in enumerate(pieces):
        if p.startswith("\u2581"):
            if cur:
                words.append((cur, cur_ids))
            cur, cur_ids = p[1:], [i]
        else:
            cur += p
            cur_ids.append(i)
    if cur:
        words.append((cur, cur_ids))
    return words
