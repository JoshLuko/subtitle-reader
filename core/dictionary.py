"""Thread-safe SQLite Personal Dictionary with offline glosses, noise quarantine,
and Russian prefix/aspect family linking.

Schema is 100% backward-compatible with existing `dictionary.sqlite` files
(`words`, `families`, `forms`), adding only an optional `quarantine` table so
1-off garbled OCR tokens never pollute your Unknown list until seen >=2 times.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import os
import re
import sqlite3
import sys
import threading

from .glossary import Glossary, shared_glossary
from .rules import RU_PREFIXES, get_morph, is_known_russian, lemmatize


RU_WORD_RE = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*")
_VALID_SINGLE_RU = frozenset("абвжикосуя")


def default_data_dir() -> str:
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "russian-subtitles")
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "russian-subtitles")


@dataclass(frozen=True)
class FamilyRow:
    lemma: str
    known: bool
    nforms: int
    tally: int
    short_gloss: str
    full_gloss: str
    accented: str
    prefix_base: str  # non-empty when linked to an existing unprefixed/aspect base


@dataclass(frozen=True)
class WordToken:
    surface: str
    lemma: str
    short_gloss: str
    full_gloss: str
    accented: str
    known: bool
    is_russian: bool
    prefix_base: str = ""


class PersonalDictionary:
    """Thread-safe SQLite vocabulary tracker with prefix-linking & quarantine."""

    QUARANTINE_PROMOTE_AT = 2  # unknown non-dictionary strings promote after N sightings

    def __init__(self, db_path: str | None = None, glossary: Glossary | None = None):
        self.glossary = glossary or shared_glossary()
        self.glossary.ensure()
        if db_path is None:
            d = default_data_dir()
            os.makedirs(d, exist_ok=True)
            db_path = os.path.join(d, "dictionary.sqlite")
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
        self._word_to_lemma: dict[str, str] = {}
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
            wcols = {r[1] for r in db.execute("PRAGMA table_info(words)")}
            if "lemma" not in wcols:
                db.execute("ALTER TABLE words ADD COLUMN lemma TEXT")
            if "count" not in wcols:
                db.execute("ALTER TABLE words ADD COLUMN count INTEGER NOT NULL DEFAULT 1")

            db.execute(
                "CREATE TABLE IF NOT EXISTS families ("
                " lemma TEXT PRIMARY KEY, known INTEGER NOT NULL DEFAULT 0,"
                " nforms INTEGER, tally INTEGER NOT NULL DEFAULT 0)"
            )
            fcols = {r[1] for r in db.execute("PRAGMA table_info(families)")}
            if "nforms" not in fcols:
                db.execute("ALTER TABLE families ADD COLUMN nforms INTEGER")
            if "tally" not in fcols:
                db.execute("ALTER TABLE families ADD COLUMN tally INTEGER NOT NULL DEFAULT 0")

            db.execute(
                "CREATE TABLE IF NOT EXISTS forms ("
                " lemma TEXT NOT NULL, form TEXT NOT NULL, PRIMARY KEY(lemma, form))"
            )
            db.execute("CREATE INDEX IF NOT EXISTS words_lemma ON words(lemma)")
            # Covering index for form prefix search (хочу -> хотеть), ё folded to е.
            db.execute(
                "CREATE INDEX IF NOT EXISTS forms_fold_lemma "
                "ON forms(replace(form, 'ё', 'е'), lemma)"
            )

            # 1-off unrecognized OCR noise quarantine
            db.execute(
                "CREATE TABLE IF NOT EXISTS quarantine ("
                " word TEXT PRIMARY KEY, count INTEGER NOT NULL DEFAULT 1)"
            )

            # Migrate any legacy rows lacking lemma/nforms
            for word, known in db.execute(
                "SELECT word, known FROM words WHERE lemma IS NULL"
            ).fetchall():
                lem = lemmatize(word)
                db.execute("UPDATE words SET lemma = ? WHERE word = ?", (lem, word))
                db.execute("INSERT OR IGNORE INTO families(lemma) VALUES(?)", (lem,))
                if known:
                    db.execute("UPDATE families SET known = 1 WHERE lemma = ?", (lem,))
            for (lem,) in db.execute(
                "SELECT lemma FROM families WHERE nforms IS NULL"
            ).fetchall():
                self._store_forms_locked(lem)
                db.execute(
                    "UPDATE families SET tally = "
                    "(SELECT COALESCE(SUM(count), 0) FROM words WHERE lemma = ?) "
                    "WHERE lemma = ?",
                    (lem, lem),
                )

            # One-time v2 self-healing migration for legacy mis-lemmatized words
            # (e.g. ладно->ладный, суть->быть, вайб->вайба, т->так, е->быть)
            u_ver = int(db.execute("PRAGMA user_version").fetchone()[0] or 0)
            if u_ver < 2:
                touched_fams: set[str] = set()
                for word, old_lem in db.execute(
                    "SELECT word, lemma FROM words WHERE lemma IS NOT NULL"
                ).fetchall():
                    if len(word) == 1 and word not in _VALID_SINGLE_RU:
                        db.execute("DELETE FROM words WHERE word = ?", (word,))
                        touched_fams.add(old_lem)
                        continue
                    new_lem = lemmatize(word)
                    if new_lem and new_lem != old_lem:
                        old_known_row = db.execute(
                            "SELECT known FROM families WHERE lemma = ?", (old_lem,)
                        ).fetchone()
                        inherit_known = (
                            int(old_known_row[0])
                            if old_known_row and old_lem not in ("быть", "так", "дать", "стоить")
                            else 0
                        )
                        db.execute("UPDATE words SET lemma = ? WHERE word = ?", (new_lem, word))
                        db.execute(
                            "INSERT OR IGNORE INTO families(lemma, known, tally) VALUES(?, ?, 0)",
                            (new_lem, inherit_known),
                        )
                        touched_fams.add(old_lem)
                        touched_fams.add(new_lem)

                for (flem,) in db.execute("SELECT lemma FROM families").fetchall():
                    if len(flem) == 1 and flem not in _VALID_SINGLE_RU:
                        db.execute("DELETE FROM forms WHERE lemma = ?", (flem,))
                        db.execute("DELETE FROM families WHERE lemma = ? AND known = 0", (flem,))

                for flem in touched_fams:
                    db.execute(
                        "UPDATE families SET tally = "
                        "(SELECT COALESCE(SUM(count), 0) FROM words WHERE lemma = ?) "
                        "WHERE lemma = ?",
                        (flem, flem),
                    )
                    row = db.execute(
                        "SELECT tally, known FROM families WHERE lemma = ?", (flem,)
                    ).fetchone()
                    if row is None:
                        continue
                    if row[0] <= 0 and not row[1]:
                        db.execute("DELETE FROM forms WHERE lemma = ?", (flem,))
                        db.execute("DELETE FROM families WHERE lemma = ?", (flem,))
                    else:
                        db.execute("DELETE FROM forms WHERE lemma = ?", (flem,))
                        self._store_forms_locked(flem)

                db.execute("PRAGMA user_version = 2")

            db.commit()

    def _warm_caches(self) -> None:
        with self._lock:
            self._known_cache = {
                lem: bool(known)
                for lem, known in self.db.execute("SELECT lemma, known FROM families")
            }
            self._word_to_lemma = {
                w: lem
                for w, lem in self.db.execute("SELECT word, lemma FROM words WHERE lemma IS NOT NULL")
            }

    def close(self) -> None:
        with self._lock:
            try:
                self.db.close()
            except Exception:  # noqa: BLE001
                pass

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

    # -- prefix / aspect variant linking -------------------------------------
    def find_prefix_base(self, lemma: str) -> str:
        """Detect if `lemma` is a prefixed/aspectual variant of an existing family.

        Checks:
          1. OpenRussian aspect partner (e.g. сделать -> делать, прочитать -> читать)
             when the partner is shorter (unprefixed base) or already in families.
          2. Deterministic Russian prefix strip (`с-`, `по-`, `про-`, `на-`, etc.)
             when `base` is already a family in the dictionary and is >= 4 chars.
        """
        low = lemma.lower()
        partner = self.glossary.aspect_partner(low)
        if partner and partner != low and partner in self._known_cache:
            # Prefer linking the longer prefixed verb to its shorter base
            if len(partner) <= len(low):
                return partner

        lem_g = self.glossary.lookup(low)
        for pref in RU_PREFIXES:
            if low.startswith(pref) and len(low) - len(pref) >= 5:
                base = low[len(pref) :]
                if base not in self._known_cache:
                    continue
                base_g = self.glossary.lookup(base)
                if base_g is None:
                    continue
                if pref == "не":
                    if lem_g is None or lem_g.pos == base_g.pos:
                        return base
                elif base_g.pos == "v" and (lem_g is None or lem_g.pos == "v"):
                    return base
        return ""

    # -- reads ---------------------------------------------------------------
    def is_known(self, lemma: str) -> bool:
        with self._lock:
            return bool(self._known_cache.get(lemma.lower(), False))

    def _enrich(self, lemma: str, known: int, nforms: int, tally: int) -> FamilyRow:
        g = self.glossary.lookup_with_morph(lemma, get_morph())
        return FamilyRow(
            lemma=lemma,
            known=bool(known),
            nforms=nforms or 0,
            tally=tally or 0,
            short_gloss=g.short_gloss if g else "",
            full_gloss=g.full_gloss if g else "",
            accented=g.accented if g else lemma,
            prefix_base=self.find_prefix_base(lemma),
        )

    def families(self) -> list[FamilyRow]:
        with self._lock:
            rows = self.db.execute(
                "SELECT lemma, known, nforms, tally FROM families ORDER BY lemma"
            ).fetchall()
            return [self._enrich(lem, k, nf, t) for lem, k, nf, t in rows]

    def family(self, lemma: str) -> FamilyRow | None:
        with self._lock:
            row = self.db.execute(
                "SELECT known, nforms, tally FROM families WHERE lemma = ?", (lemma,)
            ).fetchone()
            if row is None:
                return None
            return self._enrich(lemma, row[0], row[1], row[2])

    def forms(self, lemma: str) -> list[tuple[str, int]]:
        with self._lock:
            rows = self.db.execute(
                "SELECT f.form, COALESCE(w.count, 0) FROM forms f "
                "LEFT JOIN words w ON w.word = f.form AND w.lemma = f.lemma "
                "WHERE f.lemma = ? ORDER BY f.form",
                (lemma,),
            ).fetchall()
        return sorted(rows, key=lambda r: (r[0] != lemma, r[0]))

    def lemmas_for_form(self, prefix: str) -> set[str]:
        """Lemmas with any form starting with `prefix` (lowercase, ё already folded to е)."""
        if not prefix:
            return set()
        with self._lock:
            rows = self.db.execute(
                "SELECT DISTINCT lemma FROM forms "
                "WHERE replace(form, 'ё', 'е') >= ? AND replace(form, 'ё', 'е') < ?",
                (prefix, prefix + "￿"),
            ).fetchall()
        return {r[0] for r in rows}

    # -- writes --------------------------------------------------------------
    def _store_forms_locked(self, lemma: str, seen: str | None = None) -> None:
        forms = {lemma}
        forms.update(
            r[0] for r in self.db.execute("SELECT word FROM words WHERE lemma = ?", (lemma,))
        )
        if seen:
            forms.add(seen)
        probe = seen or next(iter(forms - {lemma}), lemma)
        morph = get_morph()
        for p in morph.parse(probe):
            if self.glossary.canonical_lemma(p.normal_form) == lemma or p.normal_form == lemma:
                forms.update(f.word for f in p.lexeme)
                break
        self.db.executemany(
            "INSERT OR IGNORE INTO forms(lemma, form) VALUES(?, ?)",
            [(lemma, f) for f in forms],
        )
        self.db.execute(
            "UPDATE families SET nforms = (SELECT COUNT(*) FROM forms WHERE lemma = ?) "
            "WHERE lemma = ?",
            (lemma, lemma),
        )

    def _should_quarantine(self, word: str) -> bool:
        """True if `word` is unrecognized by both pymorphy3 and the offline glossary."""
        if word in self._word_to_lemma:
            return False
        return not is_known_russian(word)

    def add_from(self, text: str, replaced: str = "") -> list[str]:
        """Count Russian words in `text` (delta-only against `replaced`).

        Returns deduplicated list of modified lemmas for incremental UI refresh.
        """
        counts = Counter(w.lower() for w in RU_WORD_RE.findall(text))
        if replaced:
            counts -= Counter(w.lower() for w in RU_WORD_RE.findall(replaced))
        if not counts:
            return []

        changed_lemmas: list[str] = []
        with self._lock:
            for w, n in counts.items():
                if n <= 0:
                    continue
                if len(w) == 1 and w not in _VALID_SINGLE_RU:
                    continue

                # Quarantine 1-off OCR garbage until seen >= QUARANTINE_PROMOTE_AT times
                if self._should_quarantine(w):
                    qrow = self.db.execute(
                        "SELECT count FROM quarantine WHERE word = ?", (w,)
                    ).fetchone()
                    total_q = (qrow[0] if qrow else 0) + n
                    if total_q < self.QUARANTINE_PROMOTE_AT:
                        self.db.execute(
                            "INSERT INTO quarantine(word, count) VALUES(?, ?) "
                            "ON CONFLICT(word) DO UPDATE SET count = ?",
                            (w, total_q, total_q),
                        )
                        continue
                    self.db.execute("DELETE FROM quarantine WHERE word = ?", (w,))
                    n = total_q

                lem = self._word_to_lemma.get(w)
                if lem is not None:
                    self.db.execute(
                        "UPDATE words SET count = count + ? WHERE word = ?", (n, w)
                    )
                else:
                    lem = lemmatize(w)
                    # Canonicalize prefix duplicate if an exact aspect/prefix sibling exists?
                    # Keep its own accurate lemma & gloss, but inherit Known if exact aspect partner is known?
                    # No: keep explicit control, just expose prefix_base in UI & link cleanly.
                    self.db.execute(
                        "INSERT OR REPLACE INTO words(word, known, lemma, count) "
                        "VALUES(?, 0, ?, ?)",
                        (w, lem, n),
                    )
                    self._word_to_lemma[w] = lem
                    cur = self.db.execute(
                        "INSERT OR IGNORE INTO families(lemma, known, tally) VALUES(?, 0, 0)",
                        (lem,),
                    )
                    is_new = cur.rowcount == 1
                    if is_new:
                        self._known_cache[lem] = False
                        self._store_forms_locked(lem, w)
                    elif not self.db.execute(
                        "SELECT 1 FROM forms WHERE lemma = ? AND form = ?", (lem, w)
                    ).fetchone():
                        self._store_forms_locked(lem, w)

                self.db.execute(
                    "UPDATE families SET tally = tally + ? WHERE lemma = ?", (n, lem)
                )
                if lem not in changed_lemmas:
                    changed_lemmas.append(lem)

            self.db.commit()
        return changed_lemmas

    def toggle(self, lemma: str) -> bool:
        """Flip Known/Unknown on `lemma` (inserting the family if clicked directly in transcript)."""
        lem = self.glossary.canonical_lemma(lemma.lower())
        with self._lock:
            row = self.db.execute(
                "SELECT known FROM families WHERE lemma = ?", (lem,)
            ).fetchone()
            if row is None:
                self.db.execute(
                    "INSERT INTO families(lemma, known, tally) VALUES(?, 1, 1)", (lem,)
                )
                self._store_forms_locked(lem, lem)
                new_known = True
            else:
                new_known = not bool(row[0])
                self.db.execute(
                    "UPDATE families SET known = ? WHERE lemma = ?",
                    (1 if new_known else 0, lem),
                )
            self.db.commit()
            self._known_cache[lem] = new_known
            return new_known

    def tokenize_for_transcript(self, text: str) -> list[list[WordToken]]:
        """Build per-row rich WordTokens (lemma, gloss, known) off the GUI thread.

        Lock-free: reads only in-memory caches (single dict gets, atomic under the
        GIL), so the OCR worker never waits on a dict-writer SQLite commit or on the
        GUI enriching dictionary-panel rows.
        """
        rows_out: list[list[WordToken]] = []
        for line in text.split("\n"):
            row_tokens: list[WordToken] = []
            for raw in line.split():
                m = RU_WORD_RE.search(raw)
                if m is not None:
                    core = m.group(0).lower()
                    lem = self._word_to_lemma.get(core) or lemmatize(core)
                    g = self.glossary.lookup_with_morph(lem, get_morph())
                    row_tokens.append(
                        WordToken(
                            surface=raw,
                            lemma=lem,
                            short_gloss=g.short_gloss if g else "",
                            full_gloss=g.full_gloss if g else "",
                            accented=g.accented if g else lem,
                            known=bool(self._known_cache.get(lem, False)),
                            is_russian=True,
                            prefix_base=self.find_prefix_base(lem),
                        )
                    )
                else:
                    row_tokens.append(
                        WordToken(
                            surface=raw,
                            lemma="",
                            short_gloss="",
                            full_gloss="",
                            accented="",
                            known=True,
                            is_russian=False,
                        )
                    )
            rows_out.append(row_tokens)
        return rows_out
