"""Siloed SQLite Personal Dictionary for Mandarin Chinese (`dictionary_zh.sqlite`).

Completely separate from Russian's `dictionary.sqlite` — shares zero tables,
zero caches, and zero state. Implements the exact same interface as
`PersonalDictionary` so the UI and worker can swap cleanly on language toggle.
"""

from __future__ import annotations

from collections import Counter
import os
import re
import sqlite3
import threading

from ..dictionary import FamilyRow, WordToken, default_data_dir
from .glossary import ZhGlossary, shared_zh_glossary


_CJK_RUN_RE = re.compile(r"([\u4e00-\u9fff]+)")


class ChineseDictionary:
    """Thread-safe SQLite vocabulary tracker for Mandarin Chinese with Pinyin glosses."""

    QUARANTINE_PROMOTE_AT = 2

    def __init__(self, db_path: str | None = None, glossary: ZhGlossary | None = None):
        self.glossary = glossary or shared_zh_glossary()
        self.glossary.ensure()
        if db_path is None:
            d = default_data_dir()
            os.makedirs(d, exist_ok=True)
            db_path = os.path.join(d, "dictionary_zh.sqlite")
        else:
            parent = os.path.dirname(os.path.abspath(db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")

        self._known_cache: dict[str, bool] = {}
        self._init_schema()
        self._warm_caches()

    def _init_schema(self) -> None:
        with self._lock:
            db = self.db
            db.execute(
                "CREATE TABLE IF NOT EXISTS words ("
                " word TEXT PRIMARY KEY, known INTEGER NOT NULL DEFAULT 0,"
                " lemma TEXT, count INTEGER NOT NULL DEFAULT 1)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS families ("
                " lemma TEXT PRIMARY KEY, known INTEGER NOT NULL DEFAULT 0,"
                " nforms INTEGER, tally INTEGER NOT NULL DEFAULT 0)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS forms ("
                " lemma TEXT NOT NULL, form TEXT NOT NULL, PRIMARY KEY(lemma, form))"
            )
            db.execute("CREATE INDEX IF NOT EXISTS words_lemma ON words(lemma)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS quarantine ("
                " word TEXT PRIMARY KEY, count INTEGER NOT NULL DEFAULT 1)"
            )
            db.commit()

    def _warm_caches(self) -> None:
        with self._lock:
            self._known_cache = {
                lem: bool(k) for lem, k in self.db.execute("SELECT lemma, known FROM families")
            }

    def close(self) -> None:
        with self._lock:
            self.db.close()

    def stats(self) -> tuple[int, int, int, float]:
        """Return (total_words, known_words, unknown_words, coverage_pct)."""
        with self._lock:
            row = self.db.execute(
                "SELECT COUNT(*), "
                "COALESCE(SUM(CASE WHEN known != 0 THEN 1 ELSE 0 END), 0), "
                "COALESCE(SUM(tally), 0), "
                "COALESCE(SUM(CASE WHEN known != 0 THEN tally ELSE 0 END), 0) "
                "FROM families"
            ).fetchone()
        total, known, total_tally, known_tally = (int(x or 0) for x in row)
        unknown = total - known
        coverage = (known_tally / total_tally * 100.0) if total_tally > 0 else 0.0
        return total, known, unknown, coverage

    def core_coverage(self, keep_mass: float = 0.95) -> tuple[int, float]:
        """Return (min_tally_threshold, coverage_pct) for the top `keep_mass` of sightings."""
        with self._lock:
            bands = self.db.execute(
                "SELECT tally, "
                "COALESCE(SUM(tally), 0), "
                "COALESCE(SUM(CASE WHEN known != 0 THEN tally ELSE 0 END), 0) "
                "FROM families GROUP BY tally ORDER BY tally ASC"
            ).fetchall()
        total_tally = sum(b[1] for b in bands)
        if total_tally == 0:
            return 1, 0.0
        total_known_tally = sum(b[2] for b in bands)
        noise_budget = (1.0 - keep_mass) * total_tally
        cum_tally = 0
        cum_known = 0
        cutoff_k = 0
        for t, band_tally, band_known in bands:
            cum_tally += band_tally
            cum_known += band_known
            cutoff_k = t
            if cum_tally >= noise_budget:
                break
        kept_tally = total_tally - cum_tally
        kept_known = total_known_tally - cum_known
        if kept_tally <= 0:
            return 1, (total_known_tally / total_tally * 100.0)
        return cutoff_k + 1, (kept_known / kept_tally * 100.0)

    def _entry_fields(self, lemma: str) -> tuple[str, str, str, str]:
        """Return (pinyin, panel_short_gloss, word_short_gloss, full_gloss) for a Chinese word."""
        e = self.glossary.lookup(lemma)
        if e is None:
            return "", "", "", ""
        if e.pinyin and e.short_gloss:
            panel_short = f"{e.pinyin} · {e.short_gloss}"
        else:
            panel_short = e.pinyin or e.short_gloss
        return e.pinyin, panel_short, e.short_gloss, e.full_gloss

    def is_known(self, lemma: str) -> bool:
        return self._known_cache.get(lemma, False)

    def add_from(self, text: str) -> list[str]:
        """Segment Chinese text, tally words, and return changed lemmas."""
        raw_words: list[str] = []
        for m in _CJK_RUN_RE.finditer(text):
            raw_words.extend(self.glossary.segment_cjk_run(m.group(1)))
        if not raw_words:
            return []

        counts = Counter(raw_words)
        changed: set[str] = set()
        with self._lock:
            db = self.db
            for surface, delta in counts.items():
                lemma = self.glossary.normalize(surface)
                in_dict = self.glossary.has_word(lemma)
                if not in_dict:
                    row = db.execute(
                        "SELECT count FROM quarantine WHERE word = ?", (surface,)
                    ).fetchone()
                    new_q = (row[0] if row else 0) + delta
                    if new_q < self.QUARANTINE_PROMOTE_AT:
                        db.execute(
                            "INSERT INTO quarantine(word, count) VALUES (?, ?) "
                            "ON CONFLICT(word) DO UPDATE SET count = excluded.count",
                            (surface, new_q),
                        )
                        continue
                    db.execute("DELETE FROM quarantine WHERE word = ?", (surface,))
                    delta = new_q

                known_int = 1 if self._known_cache.get(lemma, False) else 0
                db.execute(
                    "INSERT INTO families(lemma, known, nforms, tally) VALUES (?, ?, 1, ?) "
                    "ON CONFLICT(lemma) DO UPDATE SET tally = tally + excluded.tally",
                    (lemma, known_int, delta),
                )
                db.execute(
                    "INSERT INTO words(word, known, lemma, count) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(word) DO UPDATE SET count = count + excluded.count",
                    (surface, known_int, lemma, delta),
                )
                db.execute(
                    "INSERT OR IGNORE INTO forms(lemma, form) VALUES (?, ?)",
                    (lemma, surface),
                )
                self._known_cache.setdefault(lemma, bool(known_int))
                changed.add(lemma)
            db.commit()
        return sorted(changed)

    def toggle(self, lemma: str) -> bool:
        with self._lock:
            cur = self._known_cache.get(lemma, False)
            new_known = not cur
            val = 1 if new_known else 0
            self.db.execute(
                "INSERT INTO families(lemma, known, nforms, tally) VALUES (?, ?, 1, 0) "
                "ON CONFLICT(lemma) DO UPDATE SET known = excluded.known",
                (lemma, val),
            )
            self.db.execute("UPDATE words SET known = ? WHERE lemma = ?", (val, lemma))
            self.db.commit()
            self._known_cache[lemma] = new_known
            return new_known

    def family(self, lemma: str) -> FamilyRow | None:
        with self._lock:
            row = self.db.execute(
                "SELECT lemma, known, nforms, tally FROM families WHERE lemma = ?",
                (lemma,),
            ).fetchone()
        if not row:
            return None
        lem, known, nforms, tally = row
        pinyin, panel_short, _word_short, full_g = self._entry_fields(lem)
        return FamilyRow(
            lemma=lem,
            known=bool(known),
            nforms=nforms or 1,
            tally=tally or 0,
            short_gloss=panel_short,
            full_gloss=full_g,
            accented=pinyin,
            prefix_base="",
        )

    def families(self) -> list[FamilyRow]:
        with self._lock:
            rows = self.db.execute(
                "SELECT lemma, known, nforms, tally FROM families "
                "ORDER BY tally DESC, lemma ASC"
            ).fetchall()
        out: list[FamilyRow] = []
        for lem, known, nforms, tally in rows:
            pinyin, panel_short, _word_short, full_g = self._entry_fields(lem)
            out.append(
                FamilyRow(
                    lemma=lem,
                    known=bool(known),
                    nforms=nforms or 1,
                    tally=tally or 0,
                    short_gloss=panel_short,
                    full_gloss=full_g,
                    accented=pinyin,
                    prefix_base="",
                )
            )
        return out

    def forms(self, lemma: str) -> list[tuple[str, int]]:
        with self._lock:
            rows = self.db.execute(
                "SELECT word, count FROM words WHERE lemma = ? ORDER BY count DESC, word ASC",
                (lemma,),
            ).fetchall()
        return [(w, c) for w, c in rows]

    def tokenize_for_transcript(self, text: str) -> list[list[WordToken]]:
        """Segment multi-line Chinese text into clickable `WordToken` rows with pinyin+gloss."""
        rows: list[list[WordToken]] = []
        for line in text.split("\n"):
            toks: list[WordToken] = []
            pos = 0
            for m in _CJK_RUN_RE.finditer(line):
                if m.start() > pos:
                    plain = line[pos : m.start()]
                    toks.append(WordToken(plain, "", "", "", "", True, False))
                for word in self.glossary.segment_cjk_run(m.group(1)):
                    lemma = self.glossary.normalize(word)
                    pinyin, _panel_short, word_short, full_g = self._entry_fields(lemma)
                    known = self._known_cache.get(lemma, False)
                    toks.append(
                        WordToken(
                            surface=word,
                            lemma=lemma,
                            short_gloss=word_short,
                            full_gloss=full_g,
                            accented=pinyin,
                            known=known,
                            is_russian=True,  # clickable target-language word
                            prefix_base="",
                        )
                    )
                pos = m.end()
            if pos < len(line):
                toks.append(WordToken(line[pos:], "", "", "", "", True, False))
            rows.append(toks)
        return rows
