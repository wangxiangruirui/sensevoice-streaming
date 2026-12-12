"""Shared text normalisation for LibriSpeech WER, used by every evaluated system.

Rule (identical on reference and hypothesis):
  1. strip SenseVoice rich-text tags ``<|xx|>``
  2. uppercase
  3. '-' and '/' become a space; every other non [A-Z ] character (including
     apostrophes and digits' punctuation remnants) is deleted
  4. collapse runs of whitespace

Note: apostrophes are dropped on both sides ("DON'T" -> "DONT"), so a system
that omits apostrophes in its output is not penalised.  This is recorded in the
report as part of the scoring convention.
"""
from __future__ import annotations

import re

_TAG_RE = re.compile(r"<\|[^|<>]*\|>")
_KEEP = re.compile(r"[^A-Z ]+")


def strip_tags(text: str) -> str:
    return _TAG_RE.sub(" ", text)


def normalize(text: str) -> list[str]:
    """Return the normalised word list."""
    text = strip_tags(text or "")
    text = text.upper()
    text = text.replace("-", " ").replace("/", " ")
    text = _KEEP.sub("", text)
    return text.split()


def normalize_str(text: str) -> str:
    return " ".join(normalize(text))
