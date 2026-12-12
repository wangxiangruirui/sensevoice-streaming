"""CTC target construction with word/token alignment.

The whole-sentence target is produced by unifying the case of the sentence and
tokenising it with the *original* pretrained tokenizer
(``chn_jpn_yue_eng_ko_spectok.bpe.model``, 25 000 pieces, identical to
``tokens.json``).  The mapping back to the original word timestamps is kept:
each LibriSpeech word owns a contiguous run of target token ids.

The four task prefixes of SenseVoice (language, emotion, audio event, inverse
text normalisation) are **removed** -- the target is the plain transcription
only, as required by the project brief.  CTC targets never contain ``<s>`` /
``</s>``; the blank id stays 0 (the pretrained model's ``blank_id``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from . import const
from .manifest import Utterance, Word

__all__ = [
    "TargetTokens",
    "load_token_list",
    "load_tokenizer",
    "unify_case",
    "tokenize_text",
    "tokenize_utterance",
    "tokens_to_ids",
    "ids_to_tokens",
    "CTC_BLANK_ID",
]

CTC_BLANK_ID = const.CTC_BLANK_ID
#: SentencePiece word-start meta symbol
_WORD_MARK = chr(0x2581)


def unify_case(text: str) -> str:
    """Unify the sentence to lower case.

    LibriSpeech transcripts are upper case while the pretrained SentencePiece
    model is dominated by lower-case pieces (``U+2581the``, ``U+2581to``, ...); encoding
    the original upper case text would explode every word into characters.
    Lower case is therefore the unified case.
    """
    return text.lower()


def load_token_list(path: str = const.MODEL_TOKENS) -> List[str]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_tokenizer(bpe_model: str = const.MODEL_BPE):
    """Build the pretrained SentencePiece tokenizer."""
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor()
    sp.load(bpe_model)
    return sp


def _sp_pieces(sp, text: str) -> List[str]:
    return list(sp.EncodeAsPieces(text))


def _sp_ids(sp, text: str) -> List[int]:
    return list(sp.EncodeAsIds(text))


def tokenize_text(sp, text: str) -> Tuple[List[str], List[int]]:
    """Tokenise already case-unified text into (pieces, ids)."""
    pieces = _sp_pieces(sp, text)
    ids = _sp_ids(sp, text)
    if len(pieces) != len(ids):
        raise RuntimeError("piece/id length mismatch: %d vs %d"
                           % (len(pieces), len(ids)))
    return pieces, ids


@dataclass(frozen=True)
class TargetTokens:
    """Whole-sentence CTC target plus its word alignment."""

    utterance_id: str
    unify: str
    text: str
    pieces: Tuple[str, ...]
    ids: Tuple[int, ...]
    #: for each original word index, `(tok_start, tok_end)` half-open
    word_token_spans: Tuple[Optional[Tuple[int, int]], ...]
    words: Tuple[Word, ...]
    #: which alignment layout was used ('sentence_no_dummy_prefix' normally)
    alignment: str = ""

    @property
    def length(self) -> int:
        return len(self.ids)

    def token_ids_for_words(self, word_indices: Sequence[int]) -> List[int]:
        """CTC target restricted to the given words (order preserved)."""
        out: List[int] = []
        for wi in word_indices:
            span = self.word_token_spans[wi]
            if span is None:
                continue
            out.extend(self.ids[span[0]:span[1]])
        return out

    def as_dict(self) -> Dict[str, object]:
        return {
            "utterance_id": self.utterance_id,
            "text_unified": self.text,
            "target_token_ids": list(self.ids),
            "target_tokens": list(self.pieces),
            "target_len": self.length,
            "blank_id": CTC_BLANK_ID,
            "alignment": self.alignment,
            "word_token_spans": [
                None if s is None else [int(s[0]), int(s[1])]
                for s in self.word_token_spans
            ],
            "words": [w.as_list() for w in self.words],
        }


def _align_words_to_tokens(sp, words: Sequence[Word], text: str):
    """Build ``(pieces, ids, word_spans, layout)`` for one sentence.

    SentencePiece marks a word start with the ``U+2581`` meta symbol, so the
    pieces group into one run per whitespace-delimited word.  The pretrained
    ``chn_jpn_yue_eng_ko_spectok.bpe.model`` was trained with
    ``add_dummy_prefix=False``, so the *first* word carries no marker: the piece
    list then contains ``len(words) - 1`` marked starts and the first span must
    begin at piece 0.  Both layouts are handled.  Anything else falls back to
    per-word encoding, and in that case ``ids`` is rebuilt from the very same
    pieces so the spans can never drift away from the ids.
    """
    pieces = _sp_pieces(sp, text)
    ids = _sp_ids(sp, text)
    starts = [i for i, p in enumerate(pieces) if p.startswith(_WORD_MARK)]
    n = len(words)

    if n > 0 and len(starts) == n and starts[0] == 0:
        bounds = starts + [len(pieces)]
        layout = "sentence_dummy_prefix"
    elif n > 0 and len(starts) == n - 1:
        bounds = [0] + starts + [len(pieces)]
        layout = "sentence_no_dummy_prefix"
    else:
        pieces = []
        spans = []
        for w in words:
            pw = _sp_pieces(sp, unify_case(w.word))
            spans.append((len(pieces), len(pieces) + len(pw)))
            pieces.extend(pw)
        ids = [int(sp.piece_to_id(p)) for p in pieces]
        return pieces, ids, spans, "per_word"

    spans = [(bounds[i], bounds[i + 1]) for i in range(n)]
    return pieces, ids, spans, layout


def tokenize_utterance(utt: Utterance, sp=None,
                       tokenizer_path: Optional[str] = None) -> TargetTokens:
    """Build the whole-sentence CTC target of one utterance."""
    if sp is None:
        sp = load_tokenizer(tokenizer_path or const.MODEL_BPE)
    text = unify_case(utt.transcript)
    pieces, ids, spans, layout = _align_words_to_tokens(sp, utt.words, text)
    covered = sum(e - s for s, e in spans)
    if covered != len(ids):
        raise RuntimeError(
            "%s: word spans cover %d tokens but the target has %d (layout=%s)"
            % (utt.utterance_id, covered, len(ids), layout))
    return TargetTokens(
        utterance_id=utt.utterance_id,
        unify="lower",
        text=text,
        pieces=tuple(pieces),
        ids=tuple(int(i) for i in ids),
        word_token_spans=tuple(spans),
        alignment=layout,
        words=utt.words,
    )


def tokens_to_ids(sp, pieces: Sequence[str]) -> List[int]:
    return [int(sp.piece_to_id(p)) for p in pieces]


def ids_to_tokens(sp, ids: Sequence[int]) -> List[str]:
    return [sp.id_to_piece(int(i)) for i in ids]
