"""Offline Russian->English glossary, frequency ranks, and bundled English wordlist.

Loads distilled OpenRussian (~45.6k lemmas with stress marks, short/full glosses,
verb aspect partners, and frequency ranks) plus a 20k English wordlist in ~60ms.
All Russian lookups automatically fold `ё` <-> `е` so subtitle spellings like
`еще` or `все` reliably resolve to `ещё` / `всё`.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import os
import threading


_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(os.path.dirname(_HERE), "data")
_GLOSS_PATH = os.path.join(_DATA_DIR, "ru_glosses.tsv.gz")
_EN_PATH = os.path.join(_DATA_DIR, "en_words.txt.gz")


@dataclass(frozen=True)
class GlossEntry:
    bare: str
    accented: str
    pos: str
    short_gloss: str
    full_gloss: str
    partner: str
    rank: int


def fold_yo(text: str) -> str:
    return text.replace("ё", "е").replace("Ё", "Е")


class Glossary:
    """Thread-safe offline lookup for Russian glosses, ranks, and English words."""

    def __init__(
        self,
        gloss_path: str = _GLOSS_PATH,
        en_path: str = _EN_PATH,
    ):
        self._gloss_path = gloss_path
        self._en_path = en_path
        self._lock = threading.Lock()
        self._loaded = False

        self._by_bare: dict[str, GlossEntry] = {}
        self._by_folded: dict[str, GlossEntry] = {}
        self._en_words: frozenset[str] = frozenset()

    def ensure(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._load_glosses()
            self._load_english()
            self._loaded = True

    def _load_glosses(self) -> None:
        if not os.path.isfile(self._gloss_path):
            return
        by_bare: dict[str, GlossEntry] = {}
        by_folded: dict[str, GlossEntry] = {}
        with gzip.open(self._gloss_path, "rt", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 7:
                    continue
                bare, acc, pos, short_g, full_g, partner, rank_s = parts[:7]
                rank = int(rank_s) if rank_s.isdigit() else 999_999
                entry = GlossEntry(bare, acc, pos, short_g, full_g, partner, rank)
                by_bare[bare] = entry
                folded = fold_yo(bare)
                prev = by_folded.get(folded)
                if prev is None or rank < prev.rank:
                    by_folded[folded] = entry
        self._by_bare = by_bare
        self._by_folded = by_folded

    def _load_english(self) -> None:
        words: set[str] = set()
        if os.path.isfile(self._en_path):
            with gzip.open(self._en_path, "rt", encoding="utf-8") as f:
                for line in f:
                    w = line.strip().lower()
                    if w:
                        words.add(w)
        # Also absorb system dictionary on Linux if present for extra coverage
        if os.path.isfile("/usr/share/dict/words"):
            try:
                with open("/usr/share/dict/words", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        w = line.strip().lower()
                        if w.isalpha() and len(w) >= 2:
                            words.add(w)
            except OSError:
                pass
        self._en_words = frozenset(words)

    def lookup(self, lemma: str) -> GlossEntry | None:
        self.ensure()
        low = lemma.lower()
        hit = self._by_bare.get(low)
        if hit is not None:
            return hit
        return self._by_folded.get(fold_yo(low))

    def canonical_lemma(self, lemma: str) -> str:
        """Prefer `ё` spelling when the glossary has a canonical `ё` headword."""
        self.ensure()
        low = lemma.lower()
        if low in self._by_bare:
            return low
        hit = self._by_folded.get(fold_yo(low))
        if hit is not None and "ё" in hit.bare:
            return hit.bare
        return low

    def rank(self, word: str) -> int:
        hit = self.lookup(word)
        return hit.rank if hit is not None else 999_999

    def is_english(self, word: str) -> bool:
        self.ensure()
        return word.lower() in self._en_words

    def aspect_partner(self, lemma: str) -> str:
        hit = self.lookup(lemma)
        return hit.partner if hit is not None else ""


_SHARED: Glossary | None = None
_SHARED_LOCK = threading.Lock()


def shared_glossary() -> Glossary:
    global _SHARED
    with _SHARED_LOCK:
        if _SHARED is None:
            _SHARED = Glossary()
    return _SHARED
