"""Deterministic Mandarin Chinese subtitle filtering and quality helpers."""

from __future__ import annotations

import re

from .glossary import ZhGlossary, shared_zh_glossary


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WS_RE = re.compile(r"\s+")
_YT_META_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?[KMB]?\s+views\b"
    r"|\b\d+\s*(?:[smhdwy]|sec|min|hr|day|wk|mo|yr)s?\s+ago\b"
    r"|\bshow\s+more\b"
    r"|\bsubscribe\b)",
    re.IGNORECASE,
)


def has_cjk(text: str) -> bool:
    """True when `text` contains at least one CJK Unified Ideograph."""
    return bool(_CJK_RE.search(text))


def is_zh_player_ui(row: str) -> bool:
    """True when `row` has no Chinese text or looks like YouTube sidebar/player chrome."""
    s = row.strip()
    if not s or not has_cjk(s):
        return True
    if _YT_META_RE.search(s):
        return True
    # (A former "<= 4 hanzi and mostly Latin" clause dropped real mixed lines such as
    # `当superstar`; sidebar chrome is caught by _YT_META_RE and the style gate.)
    return False


def clean_zh_line(text: str) -> str:
    """Normalize whitespace in a Chinese OCR line without mangling CJK punctuation."""
    s = _WS_RE.sub(" ", text).strip()
    return s


def known_zh_word_ratio(text: str, glossary: ZhGlossary | None = None) -> float:
    """Fraction of segmented CJK words found in CC-CEDICT (0.0 .. 1.0)."""
    g = glossary or shared_zh_glossary()
    g.ensure()
    words = [w for w in g.tokenize_words(text) if has_cjk(w)]
    if not words:
        return 0.0
    known = sum(1 for w in words if g.has_word(w))
    return known / float(len(words))


def looks_like_zh_subtitle(text: str, glossary: ZhGlossary | None = None) -> bool:
    """True when `text` is clearly a multi-word Chinese subtitle (never lock as a logo)."""
    g = glossary or shared_zh_glossary()
    g.ensure()
    words = [w for w in g.tokenize_words(text) if has_cjk(w)]
    if len(words) < 2:
        return False
    known = sum(1 for w in words if g.has_word(w))
    return known >= 2
