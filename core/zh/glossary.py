"""Offline Mandarin Chinese -> English + Pinyin glossary (cleaned CC-CEDICT)
and fast longest-match word segmenter.

Loads `data/zh_glosses.tsv.gz` (~121k entries with tone-marked pinyin, short/full
glosses, and Traditional->Simplified mapping) plus `data/en_words.txt.gz`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gzip
import re
import os
import threading

from .gloss_compress import CORE_OVERRIDES, compress_gloss, referenced_words


_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "data")
_ZH_GLOSS_PATH = os.path.join(_DATA_DIR, "zh_glosses.tsv.gz")
_EN_PATH = os.path.join(_DATA_DIR, "en_words.txt.gz")


@dataclass(frozen=True)
class ZhGlossEntry:
    simp: str
    trad: str
    pinyin: str
    short_gloss: str
    full_gloss: str


_VARIANT_RE = re.compile(r"(?:old |archaic |unofficial )?variant of ([\u4e00-\u9fff])(?:\[|\b|$)")


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


class ZhGlossary:
    """Thread-safe lazy loader for cleaned CC-CEDICT + English wordlist."""

    MAX_WORD_LEN = 6

    def __init__(self, gloss_path: str = _ZH_GLOSS_PATH, en_path: str = _EN_PATH):
        self._gloss_path = gloss_path
        self._en_path = en_path
        self._lock = threading.Lock()
        self._loaded = False
        self._by_simp: dict[str, ZhGlossEntry] = {}
        # Keys whose short gloss hasn't been compressed yet (done lazily in lookup())
        self._pending: set[str] = set()
        self._trad_to_simp: dict[str, str] = {}
        self._char_fold: dict[str, str] = {}   # traditional / variant char -> simplified
        self._en_words: frozenset[str] = frozenset()

    def ensure(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            by_simp: dict[str, ZhGlossEntry] = {}
            trad_to_simp: dict[str, str] = {}
            char_fold: dict[str, str] = {}
            pending: set[str] = set()
            if os.path.isfile(self._gloss_path):
                with gzip.open(self._gloss_path, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) < 5:
                            continue
                        simp, trad, pinyin, _raw_short, full_g = parts[:5]
                        override = CORE_OVERRIDES.get(simp) or CORE_OVERRIDES.get(trad)
                        if override is not None:
                            o_py, short_g = override
                            if o_py:
                                pinyin = o_py
                            pending.discard(simp)
                        else:
                            short_g = ""
                            pending.add(simp)
                        entry = ZhGlossEntry(simp, trad, pinyin, short_g, full_g)
                        by_simp[simp] = entry
                        if trad != simp and trad not in trad_to_simp:
                            trad_to_simp[trad] = simp
                        if trad != simp and len(trad) == len(simp):
                            for tc, sc in zip(trad, simp):
                                if tc != sc and _is_cjk(tc) and tc not in char_fold:
                                    char_fold[tc] = sc
                        if len(simp) == 1:
                            vm = _VARIANT_RE.match(full_g)
                            if vm and vm.group(1) != simp and simp not in char_fold:
                                char_fold[simp] = vm.group(1)

            en_set: set[str] = set()
            if os.path.isfile(self._en_path):
                with gzip.open(self._en_path, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        w = line.strip().lower()
                        if w:
                            en_set.add(w)

            self._by_simp = by_simp
            self._trad_to_simp = trad_to_simp
            self._char_fold = char_fold
            self._pending = pending
            self._en_words = frozenset(en_set)
            self._loaded = True

    def fold_chars(self, text: str) -> str:
        """Map traditional / variant characters to simplified, char by char (for
        matching only: OCR flips between 靜/静, 獃/呆 on the same subtitle)."""
        self.ensure()
        f = self._char_fold
        return "".join(f.get(c, c) for c in text)

    def normalize(self, word: str) -> str:
        """Map Traditional Chinese headword to canonical Simplified if known."""
        self.ensure()
        if word in self._by_simp:
            return word
        return self._trad_to_simp.get(word, word)

    def lookup(self, word: str) -> ZhGlossEntry | None:
        self.ensure()
        if not word:
            return None
        key = word if word in self._by_simp else self._trad_to_simp.get(word)
        if key is None:
            return None
        return self._resolve(key)

    def _resolve(self, key: str, depth: int = 0) -> ZhGlossEntry | None:
        """Compress an entry's short gloss on first use; variants borrow their target's."""
        e = self._by_simp.get(key)
        if e is None or key not in self._pending:
            return e
        short = compress_gloss(e.full_gloss)
        if not short and depth < 2:
            for ref in referenced_words(e.full_gloss):
                target = ref if ref in self._by_simp else self._trad_to_simp.get(ref)
                if target and target != key:
                    t_entry = self._resolve(target, depth + 1)
                    if t_entry is not None and t_entry.short_gloss:
                        short = t_entry.short_gloss
                        break
        if short:
            e = replace(e, short_gloss=short)
        if short or depth == 0:
            # Only cache a blank result for a top-level lookup (its own fallback was tried)
            self._by_simp[key] = e
            self._pending.discard(key)
        return e

    def has_word(self, word: str) -> bool:
        self.ensure()
        return (word in self._by_simp) or (word in self._trad_to_simp)

    def is_english(self, word: str) -> bool:
        self.ensure()
        return word.lower() in self._en_words

    def segment_cjk_run(self, run: str) -> list[str]:
        """Forward maximum-matching segmentation of a contiguous CJK string."""
        self.ensure()
        out: list[str] = []
        n = len(run)
        i = 0
        while i < n:
            matched = None
            max_l = min(self.MAX_WORD_LEN, n - i)
            for l in range(max_l, 1, -1):
                cand = run[i : i + l]
                if cand in self._by_simp or cand in self._trad_to_simp:
                    matched = cand
                    break
            if matched is not None:
                out.append(matched)
                i += len(matched)
            else:
                out.append(run[i])
                i += 1
        return out

    def tokenize_words(self, text: str) -> list[str]:
        """Split mixed Chinese/Latin/punctuation text into word tokens for stream alignment."""
        self.ensure()
        tokens: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if _is_cjk(ch):
                j = i + 1
                while j < n and _is_cjk(text[j]):
                    j += 1
                tokens.extend(self.segment_cjk_run(text[i:j]))
                i = j
            elif ch.isspace():
                i += 1
            else:
                j = i + 1
                while j < n and not text[j].isspace() and not _is_cjk(text[j]):
                    j += 1
                tok = text[i:j]
                if tok:
                    tokens.append(tok)
                i = j
        return tokens


_SHARED_ZH_GLOSSARY: ZhGlossary | None = None


def shared_zh_glossary() -> ZhGlossary:
    global _SHARED_ZH_GLOSSARY
    if _SHARED_ZH_GLOSSARY is None:
        _SHARED_ZH_GLOSSARY = ZhGlossary()
    return _SHARED_ZH_GLOSSARY
