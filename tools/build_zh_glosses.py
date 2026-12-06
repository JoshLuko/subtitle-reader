"""Rebuild single-character rows of data/zh_glosses.tsv.gz from CC-CEDICT.

CC-CEDICT lists polyphonic / multi-form characters as several entries
(e.g. 年 "year" vs. its variant 秊 "grain; harvest (old)"). The original
build merged them blindly, so the leading sense often came from a variant
or rare reading. This script re-picks the primary entry per character:

  1. variant-only / surname-only / "used in" entries never lead
  2. lowercase readings beat proper-name readings
  3. then the reading used by the most CC-CEDICT compounds wins
     (长 cháng "long" over zhǎng "chief"; 重 zhòng over chóng)

Multi-character rows are copied unchanged. Output keeps the same 5-column
format (simp, trad, pinyin, short, full), so runtime code is unaffected.

Usage:
    python tools/build_zh_glosses.py path/to/cedict_ts.u8 [data/zh_glosses.tsv.gz]
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import os
import re
import sys


_LINE_RE = re.compile(r"^(\S+) (\S+) \[([^\]]+)\] /(.*)/\s*$")
_SYL_RE = re.compile(r"^([A-Za-zü:]+)([1-5])$")
_JUNK_RE = re.compile(
    r"^\s*(?:surname|(?:old |archaic |unofficial |ancient |Japanese )?variant of|"
    r"used in|see |also written|old form of|erhua variant)",
    re.IGNORECASE,
)
_TONES = {
    "a": "āáǎàa", "e": "ēéěèe", "i": "īíǐìi",
    "o": "ōóǒòo", "u": "ūúǔùu", "ü": "ǖǘǚǜü",
}


def _mark_syllable(syl: str) -> str:
    m = _SYL_RE.match(syl)
    if not m:
        return syl
    s = m.group(1).replace("u:", "ü").replace("U:", "Ü")
    tone = int(m.group(2))
    low = s.lower()
    if "a" in low:
        i = low.index("a")
    elif "e" in low:
        i = low.index("e")
    elif "ou" in low:
        i = low.index("o")
    else:
        vowels = [j for j, c in enumerate(low) if c in "aeiouü"]
        if not vowels:
            return s
        i = vowels[-1]
    c = _TONES[low[i]][tone - 1]
    if s[i].isupper():
        c = c.upper()
    return s[:i] + c + s[i + 1 :]


def tone_marks(pinyin: str) -> str:
    return " ".join(_mark_syllable(x) for x in pinyin.split())


def split_senses(defs: str) -> list[str]:
    """Split a CC-CEDICT definition on '/' only outside (...) brackets."""
    out: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in defs:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "/" and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur).strip())
    return [s for s in out if s]


def main(cedict_path: str, tsv_path: str) -> None:
    entries: dict[str, list[tuple[str, str, list[str]]]] = defaultdict(list)
    usage: Counter[tuple[str, str, str]] = Counter()
    with open(cedict_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            m = _LINE_RE.match(line)
            if not m:
                continue
            trad, simp, py, defs = m.groups()
            if len(simp) == 1:
                entries[simp].append((trad, py, split_senses(defs)))
            syls = py.lower().split()
            if len(simp) > 1 and len(syls) == len(simp):
                for ch, tch, syl in zip(simp, trad, syls):
                    usage[(ch, tch, syl)] += 1

    def score(simp: str, entry: tuple[str, str, list[str]]) -> tuple[int, int]:
        trad, py, senses = entry
        if not any(not _JUNK_RE.match(s) for s in senses):
            return (-1, 0)
        return (0 if py[:1].isupper() else 1, usage[(simp, trad, py.lower())])

    tmp_path = tsv_path + ".tmp"
    changed = 0
    with gzip.open(tsv_path, "rt", encoding="utf-8") as src, gzip.open(
        tmp_path, "wt", encoding="utf-8", compresslevel=9
    ) as dst:
        for line in src:
            parts = line.rstrip("\n").split("\t")
            simp = parts[0] if parts else ""
            if len(parts) >= 5 and len(simp) == 1 and simp in entries:
                ranked = sorted(entries[simp], key=lambda e: score(simp, e), reverse=True)
                trad, py, senses = ranked[0]
                full = "; ".join(s for e in ranked for s in e[2])
                short = ", ".join(senses[:2])[:40]
                new = f"{simp}\t{trad}\t{tone_marks(py)}\t{short}\t{full}\n"
                if new != line:
                    changed += 1
                dst.write(new)
            else:
                dst.write(line)
    os.replace(tmp_path, tsv_path)
    print(f"rewrote {changed} single-character rows in {tsv_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    default_tsv = os.path.join(os.path.dirname(here), "data", "zh_glosses.tsv.gz")
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else default_tsv)
