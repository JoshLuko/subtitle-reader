"""Siloed Mandarin Chinese subsystem (CC-CEDICT glossary, rules, and Personal Dictionary)."""

from .dictionary import ChineseDictionary
from .glossary import ZhGlossEntry, ZhGlossary, shared_zh_glossary
from .rules import (
    clean_zh_line,
    has_cjk,
    is_zh_player_ui,
    known_zh_word_ratio,
    looks_like_zh_subtitle,
)

__all__ = [
    "ChineseDictionary",
    "ZhGlossEntry",
    "ZhGlossary",
    "shared_zh_glossary",
    "clean_zh_line",
    "has_cjk",
    "known_zh_word_ratio",
    "looks_like_zh_subtitle",
]
