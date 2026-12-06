"""Deterministic, zero-ML linguistic and deduplication rules for Russian subtitles.

All rules run in microseconds and target concrete Russian OCR failure modes:
  1. Embedded-digit, symbol (∃->Э), & Russian orthography repair (3наю->Знаю, жы->жи, ьыл->был)
  2. Evidence-based Cyrillic/Latin homoglyph & Ukrainian-letter resolution with
     English-dictionary gating + forced-Cyrillic fallback (nricytctbie -> присутствие)
  3. 1-edit intra-Cyrillic visual confusion repair (triggered ONLY on non-words)
  4. Leading & trailing glued-word splitting (вдоме->в доме, Язакину->Я закину,
     возрастдля->возраст для) and split-word fusing (пр ивет->привет)
  5. Cross-line hyphen stitching (пере-\\nговоры -> переговоры)
  6. Mixed-case glitch normalization (ТаМ->Там, эТо->это), stray `*`/double-comma
     cleanup, trailing 1-char Latin artifact strip, player UI filtering
  7. Twin-folded dedup, word-subset suppression, fade-out ghost guard, superset
     in-place upgrade, and 2-line rolling scroll overlap merger
"""

from __future__ import annotations

from functools import lru_cache
import re
import threading

from .glossary import Glossary, _SUPPLEMENTAL_GLOSSES, fold_yo, shared_glossary


# ---------------------------------------------------------------------------
# Morphology singleton (pymorphy3) + memoized lookups
# ---------------------------------------------------------------------------
_MORPH = None
_MORPH_LOCK = threading.Lock()

# High-frequency surface words that context-free pymorphy3 systematically mis-lemmatizes
_LEMMA_OVERRIDES: dict[str, str] = {
    "все": "все",
    "всё": "всё",
    "ладно": "ладно",
    "суть": "суть",
    "данные": "данные",
    "носок": "носок",
    "черт": "чёрт",
    "воскресенье": "воскресенье",
    "боковой": "боковой",
    "половой": "половой",
    "отчего": "отчего",
    "типа": "типа",
    "стоим": "стоять",
    "стой": "стоять",
    "стойте": "стоять",
    "стою": "стоять",
    "стоишь": "стоять",
    "стоят": "стоять",
}


def get_morph():
    global _MORPH
    if _MORPH is None:
        with _MORPH_LOCK:
            if _MORPH is None:
                import pymorphy3

                _MORPH = pymorphy3.MorphAnalyzer()
    return _MORPH


@lru_cache(maxsize=16384)
def _is_known_russian_low(low: str) -> bool:
    if get_morph().word_is_known(low):
        return True
    return shared_glossary().lookup(low) is not None


def is_known_russian(word: str) -> bool:
    if not word:
        return False
    return _is_known_russian_low(word.lower())


@lru_cache(maxsize=16384)
def _lemmatize_low(low: str) -> str:
    override = _LEMMA_OVERRIDES.get(low)
    if override is not None:
        return override

    glossary = shared_glossary()
    morph = get_morph()
    parses = morph.parse(low)
    if not parses:
        return low

    # Filter out dictionary-abbreviation (т->так, е->быть, ок->около, род->родиться)
    # and archaic (суть->быть) tags when normal parses or direct glossary headwords exist.
    valid_known = [
        p for p in parses if p.is_known and "Abbr" not in p.tag and "Arch" not in p.tag
    ]
    if valid_known:
        best = valid_known[0]
        # Don't let low-confidence surname parses hijack common glossary words (боковой -> боков)
        if ("Surn" in best.tag or "Name" in best.tag or "Patr" in best.tag) and best.score < 0.5:
            if glossary.lookup(low) is not None:
                return glossary.canonical_lemma(low)
            for p in valid_known[1:]:
                if "Surn" not in p.tag and "Name" not in p.tag and "Patr" not in p.tag:
                    best = p
                    break
        return glossary.canonical_lemma(best.normal_form)

    # Unknown to pymorphy3 (or only Abbr/Arch): never let the suffix guesser mangle
    # words already present in our glossary (e.g. вайб -> вайба, ок -> около).
    if low in _SUPPLEMENTAL_GLOSSES or glossary.lookup(low) is not None:
        return glossary.canonical_lemma(low)
    if len(low) <= 2 or "Abbr" in parses[0].tag or "Arch" in parses[0].tag:
        return low
    return glossary.canonical_lemma(parses[0].normal_form)


def lemmatize(word: str) -> str:
    if not word:
        return ""
    return _lemmatize_low(word.lower())


# ---------------------------------------------------------------------------
# Character sets & homoglyph tables
# ---------------------------------------------------------------------------
def is_cyrillic_char(c: str) -> bool:
    return "\u0400" <= c <= "\u04ff"


def has_cyrillic(s: str) -> bool:
    return any(is_cyrillic_char(c) for c in s)


_UKR_BEL = set("іїєўґІЇЄЎҐ")
_SYMBOL_RU = {"\u2203": "Э"}  # math existential '∃' misread for Cyrillic 'Э'
ONLY_NON_RU = set("dfijlqsvwzDFIJLQRSUVWZ")
ONLY_RU = set("бжзйлфцчшщъыьэюяёБДЖЗЙЛПФЦЧШЩЪЫЬЭЮЯЁГИ") | _UKR_BEL

# Primary 1-to-1 look-alike map (checked FIRST before branching ambiguous twins)
_PRIMARY_TO_CYR = {
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
    "k": "к", "m": "м", "t": "т", "h": "н", "b": "в", "n": "п", "u": "и",
    "r": "г", "g": "д", "6": "б", "3": "з", "0": "о", "4": "ч",
    "і": "и", "ї": "и", "є": "е", "ў": "у", "ґ": "г",
    "І": "И", "Ї": "И", "Є": "Е", "Ў": "У", "Ґ": "Г",
    "\u2203": "Э",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У", "N": "Н",
}

_AMBIG_TO_CYR = {
    "n": "пн", "u": "иц", "r": "рг", "b": "вб", "m": "мт", "t": "тг",
    "3": "зэ", "0": "о", "6": "б", "4": "ч",
}

_FORCED_TO_CYR = {
    "s": "с", "v": "в", "i": "и", "l": "л", "d": "д", "f": "ф",
    "z": "з", "w": "ш", "j": "й", "q": "к",
    "і": "и", "ї": "и", "є": "е", "ў": "у", "ґ": "г",
    "S": "С", "V": "В", "I": "И", "L": "Л", "D": "Д", "F": "Ф",
    "Z": "З", "W": "Ш", "J": "Й", "Q": "К", "R": "Р", "U": "И", "G": "Д",
    "І": "И", "Ї": "И", "Є": "Е", "Ў": "У", "Ґ": "Г",
}

_PRIMARY_TO_LAT = {
    "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "у": "y",
    "к": "k", "м": "m", "т": "t", "н": "h", "в": "b", "п": "n", "и": "u",
    "г": "r", "д": "g", "і": "i", "ї": "i", "є": "e", "ў": "y", "ґ": "g",
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "К": "K", "М": "M",
    "О": "O", "Р": "P", "Т": "T", "Х": "X", "У": "Y", "І": "I", "Ї": "I", "Є": "E",
}

_AMBIG_TO_LAT = {"т": "tm", "н": "hn", "і": "il", "и": "un", "в": "bv"}

_LONE_RU = {
    "B": "В", "C": "С", "K": "К", "O": "О", "Y": "У", "A": "А",
    "b": "в", "c": "с", "k": "к", "o": "о", "y": "у", "a": "а",
}

_EMBEDDED_DIGIT_RU = {"3": "з", "0": "о", "6": "б", "4": "ч"}
_EMBEDDED_DIGIT_RU_UP = {"3": "З", "0": "О", "6": "Б", "4": "Ч"}

# 1-edit intra-Cyrillic visual confusions observed in PP-OCRv5 eslav
_CYR_CONFUSIONS = {
    "п": "лин", "л": "пд", "и": "пнц", "н": "пик",
    "ш": "щ", "щ": "ш", "ц": "и",
    "г": "тр", "т": "гп", "р": "гв",
    "в": "бь", "б": "вь", "ь": "вбъы", "ъ": "ь",
    "з": "э", "э": "з", "д": "ла",
    "о": "сеа", "с": "ое", "е": "со",
    "ч": "у", "у": "ч", "а": "о",
}

# Common leading Russian prepositions, pronouns, and short particles OCR glues onto the next word
_GLUED_LEAD = (
    "при", "про", "без", "под", "над", "для", "вот", "так", "как", "всё", "всю", "все", "это", "что",
    "не", "ни", "на", "по", "за", "от", "до", "из", "об", "со", "во", "ко",
    "ты", "он", "мы", "вы", "да", "но", "то", "же", "ну",
    "в", "с", "к", "о", "у", "я",
)

# Common trailing Russian prepositions/conjunctions OCR glues onto the end of a word (возрастдля)
_GLUED_TRAIL = ("для", "при", "про", "без", "под", "над", "что", "как", "или")

# Valid Russian derivational/aspectual prefixes for dictionary family linking
RU_PREFIXES = (
    "пере", "пред", "при", "про", "под", "над", "раз", "рас", "без", "бес",
    "воз", "вос", "вы", "до", "за", "из", "ис", "на", "не", "об", "от",
    "по", "со", "у", "в", "с",
)

_SIBILANT_Y = re.compile(r"([жшщчкгхЖШЩЧКГХ])ы")
_SIBILANT_YU = re.compile(r"([жшщчЖШЩЧ])ю")
_SIBILANT_YA = re.compile(r"([жшщчЖШЩЧ])я")


# ---------------------------------------------------------------------------
# Rule 1 & 2: Embedded digits, symbols, orthography, homoglyph repair
# ---------------------------------------------------------------------------
def _fix_embedded_digits(w: str, cyr_context: bool, sentence_start: bool = False) -> str:
    if not cyr_context or not any(c.isdigit() for c in w) or not any(c.isalpha() for c in w):
        return w
    alpha_count = sum(c.isalpha() for c in w)
    digit_count = sum(c.isdigit() for c in w)
    if digit_count > alpha_count:
        return w
    if not any(is_cyrillic_char(c) or c in _PRIMARY_TO_CYR for c in w if c.isalpha()):
        return w
    all_upper = all(c.isupper() for c in w if c.isalpha())
    out = []
    for i, c in enumerate(w):
        if c in _EMBEDDED_DIGIT_RU:
            if all_upper or (i == 0 and sentence_start and c in "304"):
                out.append(_EMBEDDED_DIGIT_RU_UP[c])
            else:
                out.append(_EMBEDDED_DIGIT_RU[c])
        else:
            out.append(c)
    cand = "".join(out)
    if is_known_russian(cand):
        return cand
    return w


def _russian_candidates(w: str, forced: bool = False) -> list[str]:
    primary: list[str] = []
    ambig_positions: list[tuple[int, str]] = []
    for i, c in enumerate(w):
        if is_cyrillic_char(c) and c not in _UKR_BEL:
            primary.append(c)
        elif c in _PRIMARY_TO_CYR:
            primary.append(_PRIMARY_TO_CYR[c])
            if c in _AMBIG_TO_CYR:
                ambig_positions.append((i, _AMBIG_TO_CYR[c]))
        elif forced and c in _FORCED_TO_CYR:
            primary.append(_FORCED_TO_CYR[c])
        elif c.isdigit():
            primary.append(c)
        else:
            return []

    base = "".join(primary)
    if not ambig_positions:
        return [base]

    cands = [base]
    for pos, alts in ambig_positions[:5]:
        nxt: list[str] = []
        for s in cands:
            for a in alts:
                ns = s[:pos] + a + s[pos + 1 :]
                if ns not in nxt:
                    nxt.append(ns)
        cands = nxt[:64]
    return cands


def _latin_candidates(w: str) -> list[str]:
    primary: list[str] = []
    ambig_positions: list[tuple[int, str]] = []
    for i, c in enumerate(w):
        if c.isascii():
            primary.append(c)
        elif c in _PRIMARY_TO_LAT:
            primary.append(_PRIMARY_TO_LAT[c])
            if c in _AMBIG_TO_LAT:
                ambig_positions.append((i, _AMBIG_TO_LAT[c]))
        else:
            primary.append(c)
    base = "".join(primary)
    cands = [base]
    for pos, alts in ambig_positions[:4]:
        nxt: list[str] = []
        for s in cands:
            for a in alts:
                ns = s[:pos] + a + s[pos + 1 :]
                if ns not in nxt:
                    nxt.append(ns)
        cands = nxt[:32]
    return cands


def _pick_best_russian(cands: list[str], glossary: Glossary) -> str | None:
    known = [c for c in cands if is_known_russian(c)]
    if not known:
        return None
    if len(known) == 1:
        return known[0]
    return min(known, key=lambda c: glossary.rank(lemmatize(c)))


def _pick_best_english(cands: list[str], glossary: Glossary) -> str | None:
    for c in cands:
        if glossary.is_english(c):
            return c
    return None


def _repair_orthography(w: str, glossary: Glossary) -> str:
    if not w or is_known_russian(w):
        return w
    if w[0] in ("ь", "ъ", "Ь", "Ъ") and len(w) >= 2:
        alts = ("в", "б", "л") if w[0].islower() else ("В", "Б", "Л")
        hits = [a + w[1:] for a in alts if is_known_russian(a + w[1:])]
        if hits:
            return min(hits, key=lambda c: glossary.rank(lemmatize(c)))
    for pat, repl in ((_SIBILANT_Y, r"\1и"), (_SIBILANT_YU, r"\1у"), (_SIBILANT_YA, r"\1а")):
        cand = pat.sub(repl, w)
        if cand != w and is_known_russian(cand):
            return cand
    return w


def _repair_one_edit_cyrillic(w: str, glossary: Glossary) -> str:
    if len(w) < 3 or is_known_russian(w):
        return w
    if w[0].isupper() and not w.isupper():
        return w
    low = w.lower()
    if not all(is_cyrillic_char(c) for c in low):
        return w

    hits: list[tuple[int, str]] = []
    seen: set[str] = set()
    for i, ch in enumerate(low):
        alts = _CYR_CONFUSIONS.get(ch)
        if not alts:
            continue
        for a in alts:
            cand_low = low[:i] + a + low[i + 1 :]
            if cand_low in seen:
                continue
            seen.add(cand_low)
            if get_morph().word_is_known(cand_low):
                r = glossary.rank(lemmatize(cand_low))
                hits.append((r, cand_low))

    if not hits:
        return w
    hits.sort(key=lambda x: x[0])
    if len(hits) == 1 or (hits[0][0] < 50_000 and hits[1][0] >= hits[0][0] * 10):
        best = hits[0][1]
        if w.isupper():
            return best.upper()
        if w[0].isupper():
            return best[0].upper() + best[1:]
        return best
    return w


def _normalize_mixed_case(w: str) -> str:
    """Fix OCR random mid-word capitals (ТаМ -> Там, эТо -> это, эТО -> это)."""
    if len(w) < 2 or not all(is_cyrillic_char(c) for c in w):
        return w
    if w.islower() or w.isupper() or (w[0].isupper() and w[1:].islower()):
        return w
    return (w[0].upper() + w[1:].lower()) if w[0].isupper() else w.lower()


def fix_word(
    w: str,
    cyr_line: bool = True,
    glossary: Glossary | None = None,
    sentence_start: bool = False,
) -> str:
    """Resolve one word to its proper script and repair deterministic OCR errors."""
    if not any(c.isalpha() or c in _SYMBOL_RU for c in w):
        return w
    glossary = glossary or shared_glossary()
    for sym, rep in _SYMBOL_RU.items():
        if sym in w:
            w = w.replace(sym, rep)
    w = _fix_embedded_digits(w, cyr_line, sentence_start=sentence_start)

    not_ru = sum(c in ONLY_NON_RU for c in w)
    not_en = sum(c in ONLY_RU for c in w)

    # Case 1: Only Latin-exclusive letters (e.g. Explorer, Josh, AGI, OR garbled 'nricytctbie')
    if not_ru and not not_en:
        lat_cands = _latin_candidates(w)
        best_en = _pick_best_english(lat_cands, glossary)
        if best_en is not None:
            return best_en
        # Pure ASCII acronyms (AGI, API, LLM, SDK) and short/capitalized Latin words stay English
        if w.isascii() and (w.isupper() or len(w) < 5 or w[0].isupper()):
            return lat_cands[0]
        # Not an English word! On a Cyrillic line, test forced Cyrillic -> accept ONLY if known Russian
        if cyr_line:
            ru_cands = _russian_candidates(w, forced=True)
            best_ru = _pick_best_russian(ru_cands, glossary) if ru_cands else None
            if best_ru is not None:
                return _normalize_mixed_case(best_ru)
            if ru_cands:
                repaired = _repair_one_edit_cyrillic(_repair_orthography(ru_cands[0], glossary), glossary)
                if is_known_russian(repaired):
                    return _normalize_mixed_case(repaired)
        return lat_cands[0]

    # Case 2: Both kinds of evidence -> garbled Russian word
    if not_ru and not_en:
        ru_cands = _russian_candidates(w, forced=True)
        if ru_cands:
            best = _pick_best_russian(ru_cands, glossary) or ru_cands[0]
            best = _repair_orthography(best, glossary)
            best = _repair_one_edit_cyrillic(best, glossary)
            return _normalize_mixed_case(best)
        return w

    # Case 3: Only Cyrillic-exclusive + look-alikes -> Russian
    if not_en:
        ru_cands = _russian_candidates(w, forced=True)
        best = (_pick_best_russian(ru_cands, glossary) or ru_cands[0]) if ru_cands else w
        best = _repair_orthography(best, glossary)
        best = _repair_one_edit_cyrillic(best, glossary)
        return _normalize_mixed_case(best)

    # Case 4: Pure look-alikes only (e.g. "он"/"on", "нет"/"Het", "OK", "Armory")
    ru_cands = _russian_candidates(w, forced=True)
    lat_cands = _latin_candidates(w)
    best_ru = _pick_best_russian(ru_cands, glossary) if ru_cands else None
    best_en = _pick_best_english(lat_cands, glossary)

    if cyr_line:
        if best_ru is not None:
            return _normalize_mixed_case(best_ru)
        if best_en is not None:
            return best_en
        # Unknown all-caps ASCII acronyms (MCP, PC, XP, AC) stay Latin instead of fake Cyrillic
        if w.isascii() and w.isupper() and len(w) >= 2:
            return lat_cands[0]
        return _normalize_mixed_case(ru_cands[0]) if ru_cands else w
    else:
        if best_en is not None:
            return best_en
        if best_ru is not None:
            return _normalize_mixed_case(best_ru)
        return lat_cands[0]


# ---------------------------------------------------------------------------
# Rule 4: Leading & trailing glued-word splitting + split-word fusing
# ---------------------------------------------------------------------------
def _split_glued_word(w: str) -> str:
    """Split OCR-glued function words (вдоме->в доме, Язакину->Я закину, возрастдля->возраст для)."""
    if len(w) < 3 or is_known_russian(w):
        return w
    low = w.lower()
    if not all(is_cyrillic_char(c) for c in low):
        return w

    # Leading glued preposition / pronoun / particle
    for pref in _GLUED_LEAD:
        if low.startswith(pref):
            tail = low[len(pref) :]
            min_tail = 1 if pref in ("да", "но", "ну") and tail == "я" else 3
            if len(tail) >= min_tail and get_morph().word_is_known(tail):
                return f"{w[: len(pref)]} {w[len(pref) :]}"

    # Trailing glued preposition / conjunction (e.g. возрастдля -> возраст для, несовершенностии -> несовершенности и)
    for suf in _GLUED_TRAIL:
        if low.endswith(suf) and len(low) - len(suf) >= 4:
            head = low[: -len(suf)]
            if get_morph().word_is_known(head):
                return f"{w[: -len(suf)]} {w[-len(suf) :]}"
    if low.endswith("ии") and len(low) >= 6 and get_morph().word_is_known(low[:-1]):
        return f"{w[:-1]} {w[-1]}"

    return w


def _fuse_split_tokens(tokens: list[str]) -> list[str]:
    if len(tokens) < 2:
        return tokens
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens):
            a, b = tokens[i], tokens[i + 1]
            if (
                a.isalpha()
                and b.isalpha()
                and all(is_cyrillic_char(c) for c in a + b)
                and not (is_known_russian(a) and is_known_russian(b))
                and a.lower() not in _GLUED_LEAD
            ):
                b_norm = b.lower() if (b[0].isupper() and not a.isupper()) else b
                joined = a + b_norm
                if get_morph().word_is_known(joined.lower()):
                    out.append(joined)
                    i += 2
                    continue
                # Overlapping DBNet boxes can duplicate the seam character (e.g. "друг Гом" -> "другом")
                if len(b_norm) >= 2 and a[-1].lower() == b_norm[0].lower():
                    dedup_joined = a + b_norm[1:]
                    if get_morph().word_is_known(dedup_joined.lower()):
                        out.append(dedup_joined)
                        i += 2
                        continue
        out.append(tokens[i])
        i += 1
    return out


# ---------------------------------------------------------------------------
# Rule 5 & 6: Line cleaning, hyphen stitching, player UI filtering
# ---------------------------------------------------------------------------
_WORD_SPAN_RE = re.compile(r"[^\W_\u2203]+|\u2203[^\W_]+")
_PUNCT_SPACE_RE = re.compile(r"(?<=[А-Яа-яЁё»\"')])([,.!?:;…])(?=[А-Яа-яЁё«])")
_SPACE_BEFORE_COMMA_RE = re.compile(r"\s+,")
_SPLIT_HYPHEN_RE = re.compile(r"([А-Яа-яЁё]+)\s+-([А-Яа-яЁё]+)")
_DUP_PUNCT_RE = re.compile(r"\s*,\s*,+\s*")
_LEAD_DOT_RE = re.compile(r"(?:^|\s)\.(?=[А-Яа-яЁё])")
_STRAY_STAR_RE = re.compile(r"\*(?=[А-Яа-яЁё])|(?<=[А-Яа-яЁё])\*")
_TRAIL_LAT_SPECK_RE = re.compile(r"(?<=[.!?…»\"])\s+[A-Za-z]$")
_VALID_SINGLE_RU = set("абвжикосуя")
_BLEEP_RE = re.compile(r"\[[\s_—–\-.1lI|]{1,5}\]?")
_SPEAKER_RE = re.compile(r"(?<!\S)>{1,3}(?=\s|\S)")
_PLAYER_TIME_RE = re.compile(r"\d{1,2}:\d{2}\s*/\s*\d{1,2}:\d{2}")
_HYPHEN_WRAP_RE = re.compile(r"([А-Яа-яЁё]{2,})-\n([А-Яа-яЁё]{2,})")
_URL_LATIN_RE = re.compile(
    r"^(?:https?://\S+|[A-Za-z0-9][-A-Za-z0-9.]*\."
    r"(?:com|org|net|io|ai|tv|me|co|app|dev|edu|gov|ru)"
    r"(?:/\S*)?[.,!?:;)\"»]*)$",
    re.IGNORECASE,
)
_URL_RF_RE = re.compile(r"^[A-Za-zА-Яа-яЁё0-9][-A-Za-zА-Яа-яЁё0-9.]*\.рф(?:/\S*)?[.,!?:;)\"»]*$", re.IGNORECASE)


def _try_normalize_url_token(tok: str) -> str | None:
    if "." not in tok:
        return None
    if _URL_RF_RE.match(tok):
        return tok
    lat = "".join(_PRIMARY_TO_LAT.get(c, c) for c in tok)
    if _URL_LATIN_RE.match(lat):
        return lat
    return None


def is_player_ui(row: str) -> bool:
    s = row.strip()
    if not s:
        return True
    if _PLAYER_TIME_RE.search(s):
        return True
    if not any(c.isalpha() for c in s):
        return True
    if s in {"I", "II", "l", "cc", "CC", "HD", "4K", "AUTO"}:
        return True
    return False


def clean_line(
    text: str,
    glossary: Glossary | None = None,
    cyr_hint: bool = False,
) -> str:
    glossary = glossary or shared_glossary()
    text = _BLEEP_RE.sub(" [__] ", text)
    text = _SPEAKER_RE.sub(">> ", text)
    text = _STRAY_STAR_RE.sub("", text)
    text = _LEAD_DOT_RE.sub(" ", text)
    if cyr_hint or has_cyrillic(text):
        text = _TRAIL_LAT_SPECK_RE.sub("", text.strip())
    raw_toks = text.split()
    if not raw_toks:
        return ""

    cyr_tokens = sum(
        1 for t in raw_toks if any(c in ONLY_RU or c in _SYMBOL_RU for c in t) or has_cyrillic(t)
    )
    cyr_line = cyr_hint or (cyr_tokens >= max(1, (len(raw_toks) + 1) // 2))

    fixed_toks: list[str] = []
    for idx, tok in enumerate(raw_toks):
        url_tok = _try_normalize_url_token(tok)
        if url_tok is not None:
            fixed_toks.append(url_tok)
            continue
        if cyr_line and tok in _LONE_RU:
            fixed_toks.append(_LONE_RU[tok])
            continue
        fixed = _WORD_SPAN_RE.sub(
            lambda m, s0=(idx == 0): fix_word(m.group(0), cyr_line, glossary, sentence_start=s0),
            tok,
        )
        fixed_toks.append(fixed)

    fixed_toks = _fuse_split_tokens(fixed_toks)
    split_toks: list[str] = []
    for tok in fixed_toks:
        split_toks.extend(
            _WORD_SPAN_RE.sub(lambda m: _split_glued_word(m.group(0)), tok).split()
        )
    # Strip isolated 1-char Cyrillic OCR specks that aren't valid Russian 1-letter words
    if cyr_line and len(split_toks) > 1:
        split_toks = [
            t
            for t in split_toks
            if not (len(t) == 1 and is_cyrillic_char(t) and t.lower() not in _VALID_SINGLE_RU)
        ]
    out = " ".join(split_toks)
    out = _SPLIT_HYPHEN_RE.sub(
        lambda m: f"{m.group(1)}-{m.group(2)}"
        if is_known_russian(f"{m.group(1)}-{m.group(2)}")
        else m.group(0),
        out,
    )
    out = _SPACE_BEFORE_COMMA_RE.sub(",", out)
    out = _PUNCT_SPACE_RE.sub(r"\1 ", out)
    out = _DUP_PUNCT_RE.sub(", ", out)
    # Strip stray unpaired border brackets/parens misread from subtitle box edges
    if out.count("]") > out.count("["):
        out = re.sub(r"\](?=\s|$)", "", out)
    if out.count("[") > out.count("]"):
        out = re.sub(r"(?:^|\s)\[(?=[А-Яа-яЁёA-Za-z])", " ", out)
    if out.count(")") > out.count("("):
        out = re.sub(r"\)(?=\s|$)", "", out)
    if out.count("(") > out.count(")"):
        out = re.sub(r"(?:^|\s)\((?=[А-Яа-яЁёA-Za-z])", " ", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def stitch_wrapped_hyphens(multiline: str) -> str:
    def _join(m: re.Match) -> str:
        joined = m.group(1) + m.group(2)
        if is_known_russian(joined):
            return joined
        return m.group(0)

    return _HYPHEN_WRAP_RE.sub(_join, multiline)


def known_word_ratio(text: str, glossary: Glossary | None = None) -> float:
    glossary = glossary or shared_glossary()
    words = _WORD_SPAN_RE.findall(text)
    alpha = [w for w in words if any(c.isalpha() for c in w)]
    if not alpha:
        return 0.0
    hits = sum(
        1 for w in alpha if is_known_russian(w) or glossary.is_english(w)
    )
    return hits / float(len(alpha))


# ---------------------------------------------------------------------------
# Rule 7: Dedup, subset/ghost suppression, superset upgrade, & scroll overlap
# ---------------------------------------------------------------------------
_TWIN_FOLD = str.maketrans(
    {
        "a": "а", "b": "в", "c": "с", "e": "е", "h": "н", "i": "и", "k": "к",
        "m": "м", "n": "н", "o": "о", "p": "р", "r": "г", "s": "с", "t": "т",
        "u": "и", "v": "в", "x": "х", "y": "у", "g": "д", "l": "і",
    }
)


def line_key(text: str) -> str:
    return fold_yo("".join(c for c in text.lower() if c.isalnum()))


def fold_twins(key: str) -> str:
    return key.translate(_TWIN_FOLD)


def edit_distance(a: str, b: str, cap: int) -> int:
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        row_min = i
        for j, cb in enumerate(b, 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min > cap:
            return cap + 1
        prev = cur
    return prev[-1]

