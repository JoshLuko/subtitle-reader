"""Deterministic, zero-ML linguistic and deduplication rules for Russian subtitles.

All rules run in microseconds and target concrete Russian OCR failure modes:
  1. Embedded-digit & Russian orthography repair (3наю->Знаю, жы->жи, ьыл->был)
  2. Evidence-based Cyrillic/Latin homoglyph & Ukrainian-letter resolution with
     line-context language prior (no blind 32-branch truncation)
  3. 1-edit intra-Cyrillic visual confusion repair (triggered ONLY on non-words)
  4. Glued-preposition splitting (вдоме->в доме) and split-word fusing (пр ивет->привет)
  5. Cross-line hyphen stitching (пере-\\nговоры -> переговоры)
  6. Player UI filtering, [__]/>> normalization, post-punctuation spacing
  7. Twin-folded dedup, low-conf jitter filter, and 2-line scroll overlap merger
"""

from __future__ import annotations

import re
import threading

from .glossary import Glossary, fold_yo, shared_glossary


# ---------------------------------------------------------------------------
# Morphology singleton (pymorphy3)
# ---------------------------------------------------------------------------
_MORPH = None
_MORPH_LOCK = threading.Lock()


def get_morph():
    global _MORPH
    if _MORPH is None:
        with _MORPH_LOCK:
            if _MORPH is None:
                import pymorphy3

                _MORPH = pymorphy3.MorphAnalyzer()
    return _MORPH


def is_known_russian(word: str) -> bool:
    if not word:
        return False
    low = word.lower()
    if get_morph().word_is_known(low):
        return True
    # Also check folded/unfolded yo via glossary
    return shared_glossary().lookup(low) is not None


def lemmatize(word: str) -> str:
    low = word.lower()
    parses = get_morph().parse(low)
    if not parses:
        return low
    # Prefer a dictionary-backed parse over a guessed/FakeDictionary parse
    for p in parses:
        if p.is_known:
            return shared_glossary().canonical_lemma(p.normal_form)
    return shared_glossary().canonical_lemma(parses[0].normal_form)


# ---------------------------------------------------------------------------
# Character sets & homoglyph tables
# ---------------------------------------------------------------------------
def is_cyrillic_char(c: str) -> bool:
    return "\u0400" <= c <= "\u04ff"


def has_cyrillic(s: str) -> bool:
    return any(is_cyrillic_char(c) for c in s)


_UKR_BEL = set("іїєўґІЇЄЎҐ")
ONLY_NON_RU = set("dfijlqsvwzDFIJLQRSUVWZ")
ONLY_RU = set("бжзйлфцчшщъыьэюяёБДЖЗЙЛПФЦЧШЩЪЫЬЭЮЯЁГИ") | _UKR_BEL

# Primary 1-to-1 look-alike map (checked FIRST before branching ambiguous twins)
_PRIMARY_TO_CYR = {
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
    "k": "к", "m": "м", "t": "т", "h": "н", "b": "в", "n": "п", "u": "и",
    "r": "г", "g": "д", "6": "б", "3": "з", "0": "о", "4": "ч",
    "і": "и", "ї": "и", "є": "е", "ў": "у", "ґ": "г",
    "І": "И", "Ї": "И", "Є": "Е", "Ў": "У", "Ґ": "Г",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У", "N": "Н",
}

_AMBIG_TO_CYR = {
    "n": "пн", "u": "иц", "r": "гр", "b": "вб", "m": "мт", "t": "тг",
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

# Digits inside an alphabetic word -> Russian letter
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

# Common Russian prepositions/particles OCR sometimes glues onto the next word
_GLUED_PREFIXES = (
    "не", "ни", "на", "по", "за", "от", "до", "из", "об", "со", "во", "ко",
    "при", "про", "без", "под", "над", "для",
    "в", "с", "к", "о", "у",
)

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
# Rule 1 & 2: Embedded digits, orthography, homoglyph repair + line prior
# ---------------------------------------------------------------------------
def _fix_embedded_digits(w: str, cyr_context: bool, sentence_start: bool = False) -> str:
    """Fix digits OCR misread inside an alphabetic word (3наю->Знаю, 6ыло->было)."""
    if not cyr_context or not any(c.isdigit() for c in w) or not any(c.isalpha() for c in w):
        return w
    # Leave things like 3D, 4K, MP3, 2024г untouched when mostly digits or Latin acronym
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
    """Generate Cyrillic readings with primary 1-to-1 first, then prioritized branches."""
    # Fast primary mapping first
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

    # Expand up to 4 ambiguous positions cleanly (max 16-32 candidates, never cutting off base)
    cands = [base]
    for pos, alts in ambig_positions[:4]:
        nxt: list[str] = []
        for s in cands:
            for a in alts:
                ns = s[:pos] + a + s[pos + 1 :]
                if ns not in nxt:
                    nxt.append(ns)
        cands = nxt[:48]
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
    """Fix impossible Russian letter combinations, preferring highest-frequency known word."""
    if not w or is_known_russian(w):
        return w
    # Leading ь / ъ never start a Russian word
    if w[0] in ("ь", "ъ", "Ь", "Ъ") and len(w) >= 2:
        alts = ("в", "б", "л") if w[0].islower() else ("В", "Б", "Л")
        hits = [a + w[1:] for a in alts if is_known_russian(a + w[1:])]
        if hits:
            return min(hits, key=lambda c: glossary.rank(lemmatize(c)))
    # Impossible ы/ю/я after sibilants/velars
    for pat, repl in ((_SIBILANT_Y, r"\1и"), (_SIBILANT_YU, r"\1у"), (_SIBILANT_YA, r"\1а")):
        cand = pat.sub(repl, w)
        if cand != w and is_known_russian(cand):
            return cand
    return w


def _repair_one_edit_cyrillic(w: str, glossary: Glossary) -> str:
    """1-substitution visual-confusion repair ONLY for unknown Cyrillic words."""
    if len(w) < 3 or is_known_russian(w):
        return w
    # Skip capitalized proper nouns (likely names/places not in OpenCorpora)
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
    # Accept if unique match OR dominant frequency (10x more common than runner-up)
    if len(hits) == 1 or (hits[0][0] < 50_000 and hits[1][0] >= hits[0][0] * 10):
        best = hits[0][1]
        if w.isupper():
            return best.upper()
        if w[0].isupper():
            return best[0].upper() + best[1:]
        return best
    return w


def fix_word(
    w: str,
    cyr_line: bool = True,
    glossary: Glossary | None = None,
    sentence_start: bool = False,
) -> str:
    """Resolve one word to its proper script and repair deterministic OCR errors."""
    if not any(c.isalpha() for c in w):
        return w
    glossary = glossary or shared_glossary()
    w = _fix_embedded_digits(w, cyr_line, sentence_start=sentence_start)

    not_ru = sum(c in ONLY_NON_RU for c in w)
    not_en = sum(c in ONLY_RU for c in w)

    # Case 1: Only non-Russian evidence (likely English, unless ambiguous look-alike Russian like Net->Нет)
    if not_ru and not not_en:
        ru_cands = _russian_candidates(w, forced=False)
        best_ru = _pick_best_russian(ru_cands, glossary) if ru_cands else None
        lat_cands = _latin_candidates(w)
        best_en = _pick_best_english(lat_cands, glossary)
        if best_en is not None:
            return best_en
        if best_ru is not None and cyr_line:
            return best_ru
        return lat_cands[0]

    # Case 2: Both kinds of evidence -> almost always a Russian word with a garbled letter
    if not_ru and not_en:
        ru_cands = _russian_candidates(w, forced=True)
        if ru_cands:
            best = _pick_best_russian(ru_cands, glossary) or ru_cands[0]
            best = _repair_orthography(best, glossary)
            return _repair_one_edit_cyrillic(best, glossary)
        return w

    # Case 3: Only Cyrillic-exclusive + look-alikes -> Russian
    if not_en:
        ru_cands = _russian_candidates(w, forced=True)
        best = (_pick_best_russian(ru_cands, glossary) or ru_cands[0]) if ru_cands else w
        best = _repair_orthography(best, glossary)
        return _repair_one_edit_cyrillic(best, glossary)

    # Case 4: Pure look-alikes only (e.g. "он"/"on", "нет"/"Het", "OK", "Armory", "Josh")
    ru_cands = _russian_candidates(w, forced=True)
    lat_cands = _latin_candidates(w)
    best_ru = _pick_best_russian(ru_cands, glossary) if ru_cands else None
    best_en = _pick_best_english(lat_cands, glossary)

    if cyr_line:
        if best_ru is not None:
            return best_ru
        if best_en is not None:
            return best_en
        return ru_cands[0] if ru_cands else w
    else:
        if best_en is not None:
            return best_en
        if best_ru is not None:
            return best_ru
        return lat_cands[0]


# ---------------------------------------------------------------------------
# Rule 4: Glued-word splitting & split-word fusing
# ---------------------------------------------------------------------------
def _split_glued_word(w: str) -> str:
    """Split OCR-glued preposition+word (вдоме -> в доме, незнаю -> не знаю)."""
    if len(w) < 4 or is_known_russian(w):
        return w
    low = w.lower()
    if not all(is_cyrillic_char(c) for c in low):
        return w
    for pref in _GLUED_PREFIXES:
        if low.startswith(pref) and len(low) - len(pref) >= 3:
            tail = low[len(pref) :]
            if get_morph().word_is_known(tail):
                head = w[: len(pref)]
                rest = w[len(pref) :]
                return f"{head} {rest}"
    return w


def _fuse_split_tokens(tokens: list[str]) -> list[str]:
    """Fuse adjacent fragments split by a spurious OCR space (пр ивет -> привет)."""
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
                and a.lower() not in _GLUED_PREFIXES
            ):
                joined = a + b
                if get_morph().word_is_known(joined.lower()):
                    out.append(joined)
                    i += 2
                    continue
        out.append(tokens[i])
        i += 1
    return out


# ---------------------------------------------------------------------------
# Rule 5 & 6: Line cleaning, hyphen stitching, player UI filtering
# ---------------------------------------------------------------------------
_WORD_SPAN_RE = re.compile(r"[^\W_]+")
_PUNCT_SPACE_RE = re.compile(r"(?<=[А-Яа-яЁё»\"')])([,.!?:;…])(?=[А-Яа-яЁё«])")
_BLEEP_RE = re.compile(r"\[[\s_—–\-.1lI|]{1,5}\]?")
_SPEAKER_RE = re.compile(r"(?<!\S)>{1,3}(?=\s|\S)")
_PLAYER_TIME_RE = re.compile(r"\d{1,2}:\d{2}\s*/\s*\d{1,2}:\d{2}")
_HYPHEN_WRAP_RE = re.compile(r"([А-Яа-яЁё]{2,})-\n([А-Яа-яЁё]{2,})")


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


def clean_line(text: str, glossary: Glossary | None = None) -> str:
    """Apply all per-line deterministic cleanup and script-resolution rules."""
    glossary = glossary or shared_glossary()
    text = _BLEEP_RE.sub(" [__] ", text)
    text = _SPEAKER_RE.sub(">> ", text)
    raw_toks = text.split()
    if not raw_toks:
        return ""

    # Line-context language prior
    cyr_tokens = sum(1 for t in raw_toks if any(c in ONLY_RU for c in t) or has_cyrillic(t))
    cyr_line = cyr_tokens >= max(1, (len(raw_toks) + 1) // 2)

    fixed_toks: list[str] = []
    for idx, tok in enumerate(raw_toks):
        if cyr_line and tok in _LONE_RU:
            fixed_toks.append(_LONE_RU[tok])
            continue
        fixed = _WORD_SPAN_RE.sub(
            lambda m, s0=(idx == 0): fix_word(m.group(0), cyr_line, glossary, sentence_start=s0),
            tok,
        )
        fixed_toks.append(fixed)

    # Fuse broken fragments BEFORE splitting glued prepositions
    fixed_toks = _fuse_split_tokens(fixed_toks)
    split_toks: list[str] = []
    for tok in fixed_toks:
        split_toks.extend(
            _WORD_SPAN_RE.sub(lambda m: _split_glued_word(m.group(0)), tok).split()
        )
    out = " ".join(split_toks)
    out = _PUNCT_SPACE_RE.sub(r"\1 ", out)
    return out.strip()


def stitch_wrapped_hyphens(multiline: str) -> str:
    """Stitch words split across two subtitle rows with a trailing hyphen."""

    def _join(m: re.Match) -> str:
        joined = m.group(1) + m.group(2)
        if is_known_russian(joined):
            return joined
        return m.group(0)

    return _HYPHEN_WRAP_RE.sub(_join, multiline)


def known_word_ratio(text: str, glossary: Glossary | None = None) -> float:
    """Fraction of alphabetic tokens recognized as valid Russian or English words."""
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
# Rule 7: Dedup, jitter filter, and 2-line rolling scroll overlap merger
# ---------------------------------------------------------------------------
_TWIN_FOLD = str.maketrans(
    {
        "a": "а", "b": "в", "c": "с", "e": "е", "h": "н", "i": "и", "k": "к",
        "m": "м", "n": "н", "o": "о", "p": "р", "r": "г", "s": "с", "t": "т",
        "u": "и", "v": "в", "x": "х", "y": "у", "g": "д", "l": "і",
    }
)

JITTER_WINDOW_S = 0.55
JITTER_CONF = 0.90


def line_key(text: str) -> str:
    return fold_yo("".join(c for c in text.lower() if c.isalnum()))


def fold_twins(key: str) -> str:
    return key.translate(_TWIN_FOLD)


def edit_distance(a: str, b: str, cap: int) -> int:
    """Bounded Levenshtein distance; exits early past `cap`."""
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


def _rows_match(a: str, b: str) -> bool:
    ka, kb = fold_twins(line_key(a)), fold_twins(line_key(b))
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    cap = max(1, int(0.10 * max(len(ka), len(kb))))
    return edit_distance(ka, kb, cap) <= cap


def same_subtitle(key: str, last_key: str, since_s: float, min_conf: float) -> bool:
    if not key:
        return True
    if not last_key:
        return False
    if key == last_key or (len(key) >= 8 and key in last_key):
        return True
    fk, fl = fold_twins(key), fold_twins(last_key)
    if fk == fl or (len(fk) >= 8 and fk in fl):
        return True
    if since_s <= JITTER_WINDOW_S and min_conf < JITTER_CONF:
        cap = max(2, int(0.06 * len(fl)))
        return edit_distance(fk, fl, cap) <= cap
    return False


def _is_prefix_growth(prev_key: str, new_key: str) -> bool:
    if len(prev_key) < 6:
        return False
    fp, fn = fold_twins(prev_key), fold_twins(new_key)
    if fp in fn:
        return True
    common = 0
    for a, b in zip(fp, fn):
        if a != b:
            break
        common += 1
    return common >= 0.65 * len(fp)


def classify_transition(
    prev_text: str, new_text: str, since_s: float, min_conf: float
) -> tuple[str, str, str]:
    """Classify how `new_text` relates to `prev_text`.

    Returns `(action, text_to_show, delta_baseline)`:
      - `("same", "", "")` — duplicate, ignore
      - `("replace", new_text, prev_text)` — in-place growth of the current entry
      - `("scroll", new_lines_only, "")` — rolling 2/3-line caption scrolled up:
            only the newly revealed bottom line(s) are appended & counted!
      - `("new", new_text, "")` — distinct new subtitle
    """
    prev_key = line_key(prev_text)
    new_key = line_key(new_text)
    if same_subtitle(new_key, prev_key, since_s, min_conf):
        return "same", "", ""

    if prev_text:
        prev_rows = [r for r in prev_text.split("\n") if r.strip()]
        new_rows = [r for r in new_text.split("\n") if r.strip()]

        # Detect rolling scroll: previous bottom row(s) moved up to top of new caption
        if len(prev_rows) >= 2 and len(new_rows) >= 2:
            # Check overlap of k rows (tail of prev_rows == head of new_rows)
            max_k = min(len(prev_rows), len(new_rows))
            for k in range(max_k, 0, -1):
                if all(
                    _rows_match(prev_rows[-k + i], new_rows[i]) for i in range(k)
                ):
                    novel = new_rows[k:]
                    if not novel:
                        return "same", "", ""
                    return "scroll", "\n".join(novel), ""

        # Check in-place prefix growth (same subtitle still being typed)
        if _is_prefix_growth(prev_key, new_key):
            return "replace", new_text, prev_text

    return "new", new_text, ""
