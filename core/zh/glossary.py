"""Offline Mandarin Chinese -> English + Pinyin glossary (cleaned CC-CEDICT)
and corpus-frequency Viterbi DP word segmenter.

Loads `data/zh_glosses.tsv.gz` (~121k entries with tone-marked pinyin, short/full
glosses, and Traditional->Simplified mapping), `data/zh_freqs.tsv.gz` (~95k corpus
unigram log-probabilities), plus `data/en_words.txt.gz`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import gzip
import re
import os
import threading

from .gloss_compress import (
    CORE_OVERRIDES,
    DIALECT_EQUIV_RE,
    USED_IN_RE,
    compress_gloss,
    referenced_words,
)


_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "data")
_ZH_GLOSS_PATH = os.path.join(_DATA_DIR, "zh_glosses.tsv.gz")
_ZH_FREQ_PATH = os.path.join(_DATA_DIR, "zh_freqs.tsv.gz")
_EN_PATH = os.path.join(_DATA_DIR, "en_words.txt.gz")

_UNSEEN_DICT_LOGP = -6.50   # Valid CC-CEDICT entry absent from the LM unigram vocab (min seen = -6.24)
_UNKNOWN_CHAR_LOGP = -8.50  # Single CJK char absent from CC-CEDICT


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

    def __init__(
        self,
        gloss_path: str = _ZH_GLOSS_PATH,
        en_path: str = _EN_PATH,
        freq_path: str = _ZH_FREQ_PATH,
    ):
        self._gloss_path = gloss_path
        self._en_path = en_path
        self._freq_path = freq_path
        self._lock = threading.Lock()
        self._loaded = False
        self._by_simp: dict[str, ZhGlossEntry] = {}
        self._word_logp: dict[str, float] = {}
        # Keys whose short gloss hasn't been compressed yet (done lazily in lookup())
        self._pending: set[str] = set()
        self._trad_to_simp: dict[str, str] = {}
        self._char_fold: dict[str, str] = {}   # traditional / variant char -> simplified
        self._alt_forms: dict[str, set[str]] = {}  # word -> every other script form (tooltip)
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
            alt_forms: dict[str, set[str]] = {}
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
                        if trad != simp:
                            alt_forms.setdefault(simp, set()).add(trad)
                            alt_forms.setdefault(trad, set()).add(simp)
                        if trad != simp and trad not in trad_to_simp:
                            trad_to_simp[trad] = simp
                        if trad != simp and len(trad) == len(simp):
                            for tc, sc in zip(trad, simp):
                                if tc != sc and _is_cjk(tc) and _is_cjk(sc):
                                    # file has one row per simp headword (幹/髮 rows dropped);
                                    # recover the pairs from compounds like 幹部/头髮
                                    alt_forms.setdefault(sc, set()).add(tc)
                                    alt_forms.setdefault(tc, set()).add(sc)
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

            word_logp: dict[str, float] = {}
            if self._freq_path and os.path.isfile(self._freq_path):
                with gzip.open(self._freq_path, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        w, sep, cost_s = line.rstrip("\n").partition("\t")
                        if sep and w:
                            try:
                                word_logp[w] = -int(cost_s) * 0.01
                            except ValueError:
                                pass

            self._by_simp = by_simp
            self._word_logp = word_logp
            self._trad_to_simp = trad_to_simp
            self._char_fold = char_fold
            self._alt_forms = alt_forms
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

    def alt_forms(self, word: str) -> list[str]:
        """Every other Simplified/Traditional form of `word` (e.g. 干 -> 乾, 幹)."""
        self.ensure()
        return sorted(self._alt_forms.get(word, ()))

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

        def borrowed() -> str:
            for ref in referenced_words(e.full_gloss):
                target = ref if ref in self._by_simp else self._trad_to_simp.get(ref)
                if target and target != key:
                    t_entry = self._resolve(target, depth + 1)
                    if t_entry is not None and t_entry.short_gloss:
                        return t_entry.short_gloss
            return ""

        short = ""
        # "dialectal equivalent of 什麼|什么" (啥, 咋, 为啥): the word means what its
        # standard equivalent means, ahead of any literary leftovers ("to bite").
        if depth < 2 and DIALECT_EQUIV_RE.match(e.full_gloss):
            short = borrowed()
        if not short:
            short = compress_gloss(e.full_gloss)
        if not short and depth < 2:
            short = borrowed()
        if not short and depth < 2:
            # Bound syllable ("used in 檸檬|柠檬"): name the word it lives in
            m = USED_IN_RE.search(e.full_gloss)
            if m:
                forms = [w for w in m.group(1).split("|") if w]
                word = forms[-1]
                # Only a compound that actually contains this character (not a
                # component description like "used in 受, 妥, 乳")
                if len(word) >= 2 and (key in word or e.trad in "".join(forms)):
                    target = word if word in self._by_simp else self._trad_to_simp.get(word)
                    t_entry = self._resolve(target, depth + 1) if target and target != key else None
                    short = (
                        f"(in {word}) {t_entry.short_gloss}"
                        if t_entry and t_entry.short_gloss
                        else f"(in {word})"
                    )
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
        """1-pass Viterbi DP segmentation maximizing corpus unigram log-probability."""
        self.ensure()
        n = len(run)
        if n <= 1:
            return [run] if n == 1 else []

        by_simp = self._by_simp
        trad_to_simp = self._trad_to_simp
        word_logp = self._word_logp
        max_w = self.MAX_WORD_LEN

        dp = [-1e9] * (n + 1)
        step = [1] * n
        dp[n] = 0.0

        for i in range(n - 1, -1, -1):
            lim = min(max_w, n - i)
            best_s = -1e9
            best_l = 1
            # Descending length breaks exact log-prob ties in favour of longer compounds
            for l in range(lim, 0, -1):
                cand = run[i : i + l]
                simp = cand if cand in by_simp else trad_to_simp.get(cand)
                if simp is not None:
                    sc = word_logp.get(simp, _UNSEEN_DICT_LOGP) + dp[i + l]
                    if sc > best_s:
                        best_s = sc
                        best_l = l
                elif l == 1:
                    sc = _UNKNOWN_CHAR_LOGP + dp[i + 1]
                    if sc > best_s:
                        best_s = sc
                        best_l = 1
            dp[i] = best_s
            step[i] = best_l

        out: list[str] = []
        i = 0
        while i < n:
            l = step[i]
            out.append(run[i : i + l])
            i += l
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
