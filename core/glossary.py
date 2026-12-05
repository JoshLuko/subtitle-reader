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


# High-frequency everyday pronouns, discourse markers, homograph overrides, and modern
# Russian/YouTube vocabulary absent from (or mis-glossed in) OpenRussian's headword list.
# Entries here intentionally OVERRIDE `ru_glosses.tsv.gz` when `bare` collides.
_SUPPLEMENTAL_GLOSSES: dict[str, tuple[str, str, str, str, int]] = {
    # lemma: (accented, pos, short_gloss, full_gloss, rank)
    # -- High-frequency homograph & single-sense TSV traps -------------------
    "ага": ("ага́", "intj", "aha, yeah, uh-huh", "aha, yeah, uh-huh (affirmation)", 400),
    "стать": ("стать", "v", "become, begin", "become, begin, start", 5),
    "тут": ("тут", "adv", "here", "here, right here, at this point", 11),
    "уж": ("уж", "prcl", "already, really", "already, really, indeed", 26),
    "есть": ("есть", "v", "there is, is / eat", "there is, have; to eat", 15),
    "всё": ("всё", "pron", "everything, all", "everything, all; still, always", 20),
    "все": ("все", "pron", "everyone, all", "everyone, everybody, all", 25),
    "подать": ("пода́ть", "v", "serve, submit, hand", "serve, give, hand, submit", 660),
    "ничего": ("ничего́", "pron", "nothing / it's okay", "nothing; not bad, it's okay", 95),
    "блин": ("блин", "intj", "damn, shoot (lit. pancake)", "damn, shoot (colloq.); pancake", 800),
    "хрен": ("хрен", "n", "hell, damn (lit. horseradish)", "hell, damn (slang); horseradish", 1142),
    "ладно": ("ла́дно", "prcl", "okay, alright", "okay, alright, well, fine", 74),
    "суть": ("суть", "n", "essence, point", "essence, gist, core, point", 644),
    "данные": ("да́нные", "n", "data, findings", "data, information, findings", 350),
    "черт": ("чёрт", "n", "devil, damn", "devil, damn, heck", 448),
    "чёрт": ("чёрт", "n", "devil, damn", "devil, damn, heck", 448),
    "воскресенье": ("воскресе́нье", "n", "Sunday", "Sunday", 1217),
    "носок": ("носо́к", "n", "sock", "sock; toe (of shoe/foot)", 1334),
    "сорока": ("со́рок", "num", "forty (obl.) / magpie", "forty (inflected); magpie", 2500),
    "боковой": ("боково́й", "adj", "side, lateral", "side, lateral", 263),
    "половой": ("полово́й", "adj", "sex, sexual, floor", "sexual, gender; floor", 388),
    "отчего": ("отчего́", "adv", "why, from what", "why, for what reason", 142),
    "типа": ("ти́па", "prcl", "like, sort of", "like, sort of, kind of (colloq.)", 300),
    "получаться": ("получа́ться", "v", "turn out, work out", "turn out, work out, manage", 200),
    "мурашки": ("мура́шки", "n", "goosebumps, chills", "goosebumps, shivers", 4500),
    # -- Dirty / typo / meta-grammar OpenRussian gloss cleanups --------------
    "говорить": ("говори́ть", "v", "speak, talk, say", "speak, talk, say, tell", 5),
    "мол": ("мол", "prcl", "supposedly, they say", "supposedly, he/they say (quotative)", 353),
    "посадить": ("посади́ть", "v", "seat, plant, land", "seat, put; plant; land; imprison", 422),
    "собственно": ("со́бственно", "adv", "actually, strictly", "actually, properly, strictly speaking", 122),
    "хрипло": ("хри́пло", "adv", "hoarsely", "hoarsely, gruffly", 323),
    "пусть": ("пусть", "prcl", "let, even if", "let, let it be, even if", 60),
    "что": ("что", "conj", "that, what", "what; that (conjunction)", 3),
    "чем": ("чем", "conj", "than / with what", "than; instrumental of 'что'", 80),
    "чём": ("чём", "pron", "about what", "about what (prepositional of 'что')", 24),
    "её": ("её", "pron", "her, hers", "her, hers, its", 35),
    "его": ("его́", "pron", "him, his, its", "him, his, its", 22),
    "их": ("их", "pron", "them, their", "them, their, theirs", 30),
    "мне": ("мне", "pron", "to me, me", "to me, for me", 40),
    "меня": ("меня́", "pron", "me", "me, of me", 38),
    "тебя": ("тебя́", "pron", "you", "you (acc./gen.)", 55),
    "тебе": ("тебе́", "pron", "to you", "to you, for you", 58),
    "нам": ("нам", "pron", "to us", "to us, for us", 65),
    "нас": ("нас", "pron", "us", "us, of us", 62),
    "вам": ("вам", "pron", "to you", "to you, for you (pl./formal)", 70),
    "вас": ("вас", "pron", "you", "you (pl./formal acc./gen.)", 68),
    "ему": ("ему́", "pron", "to him, to it", "to him, to it", 75),
    "ей": ("ей", "pron", "to her, by her", "to her, for her, by her", 85),
    "им": ("им", "pron", "to them / by him", "to them; by him/it", 90),
    "сам": ("сам", "pron", "oneself, himself", "oneself, himself, myself, yourself", 48),
    "себя": ("себя́", "pron", "oneself", "oneself (myself, yourself, himself)", 42),
    # -- Everyday pronouns, discourse markers, & modern spoken vocabulary ----
    "наш": ("наш", "pron", "our, ours", "our, ours", 18),
    "ваш": ("ваш", "pron", "your, yours", "your, yours (pl./formal)", 40),
    "короче": ("коро́че", "conj", "in short, basically", "in short, basically, shorter", 250),
    "значит": ("зна́чит", "conj", "so, that means", "so, therefore, that means", 120),
    "скажем": ("ска́жем", "conj", "say, let's say", "say, let's say, for example", 400),
    "точнее": ("точне́е", "conj", "more precisely", "more precisely, rather", 600),
    "предположим": ("предполо́жим", "conj", "suppose, let's say", "suppose, let's assume", 1500),
    "пускай": ("пуска́й", "conj", "let (it be)", "let (it be), even if", 1200),
    "поверь": ("пове́рь", "v", "believe me", "believe me, trust me", 900),
    "сие": ("сие́", "pron", "this (arch./formal)", "this (archaic/formal)", 3500),
    "немногие": ("немно́гие", "pron", "few, not many", "few, not many people", 2200),
    "многое": ("мно́гое", "pron", "much, many things", "much, a lot, many things", 950),
    "многий": ("мно́гий", "adj", "many, much", "many, much", 800),
    "основный": ("основно́й", "adj", "main, basic", "main, basic, fundamental", 350),
    "прям": ("прям", "prcl", "really, straight up", "really, right, straight up (colloq.)", 600),
    "угу": ("угу́", "intj", "uh-huh, yeah", "uh-huh, yeah, mhm", 500),
    "ок": ("ок", "intj", "OK, okay", "OK, okay", 800),
    "окей": ("оке́й", "intj", "okay", "okay", 900),
    "э-э": ("э-э", "intj", "uh, er", "uh, er (hesitation)", 1500),
    "эм": ("эм", "intj", "um, uh", "um, uh (hesitation)", 2000),
    "вау": ("ва́у", "intj", "wow", "wow", 1800),
    "аминь": ("ами́нь", "intj", "amen", "amen", 4000),
    "иисус": ("Иису́с", "n", "Jesus", "Jesus", 900),
    "сорри": ("со́рри", "intj", "sorry", "sorry (colloq.)", 6000),
    "хоп": ("хоп", "intj", "hop, bam", "hop, presto, bam", 5000),
    "цап": ("цап", "intj", "snatch, grab", "snatch, snap, grab", 7000),
    "бах": ("бах", "intj", "bang, boom", "bang, boom", 4500),
    "хлоп": ("хлоп", "intj", "clap, slap", "clap, slap, pop", 4500),
    "ха-ха": ("ха-ха́", "intj", "ha-ha", "ha-ha (laughter)", 2000),
    "хи-хи": ("хи-хи́", "intj", "hee-hee", "hee-hee (giggle)", 4000),
    "тук-тук": ("тук-ту́к", "intj", "knock-knock", "knock-knock", 5000),
    "шоу": ("шо́у", "n", "show", "show, TV show, spectacle", 1400),
    "шоу-бизнес": ("шо́у-би́знес", "n", "show business", "show business, entertainment industry", 4500),
    "подкаст": ("подка́ст", "n", "podcast", "podcast", 3000),
    "стендап": ("стенда́п", "n", "stand-up (comedy)", "stand-up comedy", 2600),
    "продюсер": ("продю́сер", "n", "producer", "producer", 2800),
    "клип": ("клип", "n", "music video, clip", "music video, video clip", 2600),
    "сухарик": ("суха́рик", "n", "crouton, rusk", "crouton, crisp rusk", 5500),
    "чувак": ("чува́к", "n", "dude, guy", "dude, guy, buddy (slang)", 2400),
    "чел": ("чел", "n", "guy, dude", "guy, dude, person (slang)", 2500),
    "диджей": ("дидже́й", "n", "DJ", "DJ, disc jockey", 5000),
    "инстаграм": ("инстагра́м", "n", "Instagram", "Instagram", 3200),
    "соцсеть": ("соцсе́ть", "n", "social network", "social network, social media", 2800),
    "лайк": ("лайк", "n", "like (social)", "like (social media)", 3200),
    "лайковый": ("ла́йковый", "adj", "kid-leather / like", "kid-leather; relating to likes", 12000),
    "руб": ("руб.", "n", "ruble (abbr.)", "ruble (abbreviation)", 3500),
    "млн": ("млн", "n", "million (abbr.)", "million (abbreviation)", 1200),
    "тв": ("ТВ", "n", "TV", "TV, television", 2200),
    "гц": ("Гц", "n", "Hz (hertz)", "hertz (frequency unit)", 8000),
    "фбр": ("ФБР", "n", "FBI", "Federal Bureau of Investigation (FBI)", 3500),
    "цру": ("ЦРУ", "n", "CIA", "Central Intelligence Agency (CIA)", 3800),
    "го": ("го", "intj", "let's go", "let's go (slang)", 6000),
    "супер": ("су́пер", "adj", "super, awesome", "super, awesome, great", 1600),
    "прикольно": ("прико́льно", "adv", "cool, fun", "cool, fun, neat (colloq.)", 2200),
    "классно": ("кла́ссно", "adv", "awesome, great", "awesome, great, cool", 2100),
    "клёво": ("клёво", "adv", "cool, awesome", "cool, awesome (colloq.)", 3500),
    "офигенно": ("офиге́нно", "adv", "awesome, amazing", "awesome, amazing (slang)", 3800),
    "вживую": ("вживу́ю", "adv", "live, in person", "live, in person, face to face", 3400),
    "капец": ("капе́ц", "intj", "crazy, no way", "crazy, darn, disaster (colloq.)", 3200),
    "хайп": ("хайп", "n", "hype", "hype, buzz (slang)", 4200),
    "вайб": ("вайб", "n", "vibe", "vibe, atmosphere (slang)", 4500),
    "хак": ("хак", "n", "hack", "hack, lifehack", 5000),
    "рилс": ("рилс", "n", "Reels (short video)", "Reels (short-form social video)", 6500),
    "плюс-минус": ("плюс-ми́нус", "adv", "plus or minus", "plus or minus, roughly, give or take", 3000),
    "наконец-то": ("наконе́ц-то", "adv", "finally, at last", "finally, at last", 1100),
    "по-своему": ("по-сво́ему", "adv", "in one's own way", "in one's own way", 2600),
    "по-детски": ("по-де́тски", "adv", "childishly", "childishly, like a child", 4200),
    "по-взрослому": ("по-взро́слому", "adv", "like an adult", "like an adult, seriously", 4500),
    "по-любому": ("по-любо́му", "adv", "anyway, for sure", "anyway, definitely, for sure (colloq.)", 2400),
    "по-простому": ("по-просто́му", "adv", "simply, plainly", "simply, plainly, informally", 4500),
    "по-человечески": ("по-челове́чески", "adv", "humanely, decently", "humanely, decently, properly", 3200),
    "чей-то": ("че́й-то", "pron", "someone's", "someone's, somebody's", 1900),
    "сколько-то": ("ско́лько-то", "pron", "some amount", "some amount, a certain number", 3600),
    "зачем-то": ("заче́м-то", "adv", "for some reason", "for some reason, to some purpose", 2400),
    "откуда-то": ("отку́да-то", "adv", "from somewhere", "from somewhere", 2200),
    "какой-либо": ("како́й-либо", "pron", "any, some", "any, some kind of", 1800),
    "какой-нибудь": ("како́й-нибудь", "pron", "any, some", "any, some", 1200),
    "кто-нибудь": ("кто́-нибудь", "pron", "anyone, someone", "anyone, someone, anybody", 1100),
    "что-нибудь": ("что́-нибудь", "pron", "anything, something", "anything, something", 950),
    "где-нибудь": ("где́-нибудь", "adv", "anywhere, somewhere", "anywhere, somewhere", 1500),
    "куда-нибудь": ("куда́-нибудь", "adv", "somewhere, anywhere", "somewhere, anywhere", 1700),
    "когда-нибудь": ("когда́-нибудь", "adv", "someday, ever", "someday, ever, at some time", 1300),
    "как-нибудь": ("ка́к-нибудь", "adv", "somehow, sometime", "somehow, sometime", 1600),
    "подписаться": ("подписа́ться", "v", "subscribe, sign up", "subscribe, follow, sign one's name", 2200),
    "отписаться": ("отписа́ться", "v", "unsubscribe, reply", "unsubscribe; write back, report", 3200),
    "врубиться": ("вруби́ться", "v", "get it, catch on", "get it, catch on (slang); cut into", 4200),
    "сняться": ("сня́ться", "v", "star in, be filmed", "star in, be photographed/filmed, come off", 2400),
    "переключиться": ("переключи́ться", "v", "switch over", "switch over, change focus", 2800),
    "откашливаться": ("отка́шливаться", "v", "clear one's throat", "clear one's throat, cough up", 5500),
    "поржать": ("поржа́ть", "v", "have a laugh", "have a laugh, crack up (slang)", 4200),
    "подохнуть": ("подо́хнуть", "v", "die, croak", "die, croak (colloq.)", 4500),
    "когнитивный": ("когнити́вный", "adj", "cognitive", "cognitive", 5000),
    "эксклюзивный": ("эксклюзи́вный", "adj", "exclusive", "exclusive", 4200),
    "нишевый": ("ни́шевый", "adj", "niche", "niche", 6500),
    "эмалевый": ("эма́левый", "adj", "enamel", "enamel, enameled", 8000),
    "бля": ("бля", "intj", "damn, f*** (slang)", "damn, f*** (vulgar filler)", 2500),
    "бляха-муха": ("бля́ха-му́ха", "intj", "darn it, gosh", "darn it, gosh (euphemism)", 5500),
    "нахуй": ("на́хуй", "adv", "f*** off / at all", "f*** off; why the hell (vulgar)", 3000),
    "похуй": ("по́хуй", "adv", "don't care (vulgar)", "couldn't care less (vulgar)", 3200),
    "хуйня": ("хуйня́", "n", "bullshit, nonsense", "bullshit, crap, nonsense (vulgar)", 3000),
    "охуенный": ("охуе́нный", "adj", "f***ing awesome", "f***ing awesome, incredible (vulgar)", 3800),
    "хуёво": ("хуёво", "adv", "shitty, badly", "shitty, awful, badly (vulgar)", 4200),
}

_PROPER_TAGS = ("Name", "Surn", "Patr", "Geox", "Orgn", "Trad")
_SKIP_FALLBACK_TAGS = _PROPER_TAGS + ("Abbr", "Arch")


def _dedup_gloss_terms(gloss: str) -> str:
    """Collapse stuttered OpenRussian short glosses (`on, on` -> `on`, `you, you` -> `you`)."""
    if "," not in gloss:
        return gloss
    seen: set[str] = set()
    kept: list[str] = []
    for part in gloss.split(","):
        s = part.strip()
        low = s.lower()
        if s and low not in seen:
            seen.add(low)
            kept.append(s)
    return ", ".join(kept) if kept else gloss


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
        self._morph_cache: dict[str, GlossEntry | None] = {}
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
                short_g = _dedup_gloss_terms(short_g)
                entry = GlossEntry(bare, acc, pos, short_g, full_g, partner, rank)
                by_bare[bare] = entry
                folded = fold_yo(bare)
                prev = by_folded.get(folded)
                if prev is None or rank < prev.rank:
                    by_folded[folded] = entry
        for bare, (acc, pos, short_g, full_g, rank) in _SUPPLEMENTAL_GLOSSES.items():
            prev_bare = by_bare.get(bare)
            partner = prev_bare.partner if prev_bare is not None else ""
            entry = GlossEntry(bare, acc, pos, short_g, full_g, partner, rank)
            by_bare[bare] = entry
            folded = fold_yo(bare)
            prev_folded = by_folded.get(folded)
            if prev_folded is None or prev_folded.bare == bare or rank < prev_folded.rank:
                by_folded[folded] = entry
        self._by_bare = by_bare
        self._by_folded = by_folded

    def _load_english(self) -> None:
        # Use strictly the curated 20k common English wordlist (avoid /usr/share/dict/words,
        # which contains obscure Latin/species strings like "ara" that block Ага repair).
        words: set[str] = set()
        if os.path.isfile(self._en_path):
            with gzip.open(self._en_path, "rt", encoding="utf-8") as f:
                for line in f:
                    w = line.strip().lower()
                    if w:
                        words.add(w)
        self._en_words = frozenset(words)

    def lookup(self, lemma: str) -> GlossEntry | None:
        self.ensure()
        low = lemma.lower()
        hit = self._by_bare.get(low)
        if hit is not None:
            return hit
        return self._by_folded.get(fold_yo(low))

    def lookup_with_morph(self, lemma: str, morph) -> GlossEntry | None:
        """Look up `lemma` with cached, high-precision morphological fallbacks.

        Recovers OpenRussian misses caused by pymorphy3 lemmatization differences
        (pluralia tantum `деньга`->`деньги`, secondary parses `часами`->`часы`,
        `-о` adverbs -> base adjective, `-ся` reflexive verbs -> base verb,
        and hyphenated `-то`/`по-` forms) while skipping proper nouns.
        """
        direct = self.lookup(lemma)
        if direct is not None:
            return direct
        low = lemma.lower()
        if low in self._morph_cache:
            return self._morph_cache[low]
        res = self._resolve_morph_fallback(low, morph)
        self._morph_cache[low] = res
        return res

    def _resolve_morph_fallback(self, low: str, morph) -> GlossEntry | None:
        if len(low) < 2:
            return None

        # 1. Hyphenated -то/-нибудь/-либо or по-... adverbials
        if "-" in low:
            parts = low.split("-")
            if len(parts) == 2:
                if parts[1] in ("нибудь", "либо"):
                    h = self.lookup(parts[0])
                    if h is not None:
                        return GlossEntry(
                            low, low, h.pos, f"any {h.short_gloss}",
                            f"any / some ({h.full_gloss})", "", h.rank + 400,
                        )
                if parts[1] == "то":
                    h = self.lookup(parts[0])
                    if h is not None:
                        return GlossEntry(
                            low, low, h.pos, f"{h.short_gloss} (emph.)",
                            f"{h.full_gloss} (emphatic -то)", "", h.rank + 400,
                        )
                if parts[0] == "по" and len(parts[1]) >= 3:
                    for p in morph.parse(parts[1]):
                        if p.is_known:
                            h = self.lookup(p.normal_form)
                            if h is not None:
                                return GlossEntry(
                                    low, low, "adv", f"in {h.short_gloss} way",
                                    f"in a {h.full_gloss} manner", "", h.rank + 500,
                                )

        parses = morph.parse(low)
        if not parses:
            return None
        top = parses[0]
        # Never fabricate a common-noun gloss for personal names / surnames / cities / abbrs
        if any(t in top.tag for t in _SKIP_FALLBACK_TAGS):
            return None

        # 2. Secondary known pymorphy3 parses (e.g. сложа -> сложить)
        for p in parses:
            if not p.is_known or p.score < 0.20:
                continue
            if any(t in p.tag for t in _SKIP_FALLBACK_TAGS):
                continue
            h = self.lookup(p.normal_form)
            if h is not None:
                return h

        # 3. Pluralia-tantum nouns (деньга -> деньги, аплодисмент -> аплодисменты)
        if top.is_known and top.tag.POS == "NOUN":
            for f in top.lexeme:
                if "plur" in f.tag and "nomn" in f.tag:
                    h = self.lookup(f.word)
                    if h is not None:
                        return h

        # 4. Adverbs in -о/-е derived from an adjective in OpenRussian
        if top.is_known and top.tag.POS == "ADVB" and low.endswith(("о", "е")) and len(low) >= 5:
            stem = low[:-1]
            for suf in ("ый", "ий", "ой"):
                h = self.lookup(stem + suf)
                if h is not None:
                    return GlossEntry(
                        low, low, "adv", f"{h.short_gloss} (adv.)",
                        f"{h.full_gloss} (adverb)", "", h.rank + 300,
                    )

        # 5. Reflexive verbs in -ся -> base verb in OpenRussian
        if top.is_known and top.tag.POS in ("INFN", "VERB") and low.endswith("ся") and len(low) >= 6:
            h = self.lookup(low[:-2])
            if h is not None:
                return GlossEntry(
                    low, low, "v", f"{h.short_gloss} (refl.)",
                    f"{h.full_gloss} (reflexive)", h.partner, h.rank + 300,
                )

        return None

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
