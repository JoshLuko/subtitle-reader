"""Compact interlinear gloss compressor for CC-CEDICT senses (Mandarin only).

Turns dictionary prose into a single short sense suitable for interlinear display:
  "to be (followed by substantives only)" -> "be"
  "Spaniard; Spanish person"             -> "Spaniard"
  "one-stop (service, shop etc)"         -> "one-stop"
  "old form of 爲" / "variant of 吗"      -> dropped
The full multi-sense gloss is still shown on hover.
"""

from __future__ import annotations

import re


MAX_SHORT = 18

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_PAREN_RE = re.compile(r"\s*[(\[（][^)\]）]*[)\]）]")
_FILLER_RE = re.compile(r"\b(?:sth|sb|etc)\b\.?|\.\.\.|…|~", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

_JUNK_SENSE_RE = re.compile(
    r"^(?:"
    r".*\bform of\b|"
    r".*\bvariant of\b|"
    r"variant\b|"
    r".*\bsurname\b|"
    r"see\b|see also\b|"
    r"used in\b|"
    r"abbr\.?\b|"
    r"CL:|"
    r"also (?:written|pr\.?|pronounced)\b|"
    r"same as\b|"
    r"classifier\b|"
    r"(?:pr\.|pronounced)\b"
    r")",
    re.IGNORECASE,
)

# Hand-tuned spoken-Mandarin core: (pinyin_override or "", short_gloss)
CORE_OVERRIDES: dict[str, tuple[str, str]] = {
    "是": ("shì", "is"),
    "了": ("le", "(done)"),
    "的": ("de", "'s"),
    "地": ("de", "-ly"),
    "得": ("de", "(degree)"),
    "在": ("zài", "at / -ing"),
    "着": ("zhe", "-ing"),
    "過": ("guò", "(ever)"),
    "过": ("guò", "(ever)"),
    "被": ("bèi", "by"),
    "把": ("bǎ", "(obj.)"),
    "吗": ("ma", "?"),
    "嗎": ("ma", "?"),
    "呢": ("ne", "…?"),
    "吧": ("ba", "right?"),
    "啊": ("a", "ah!"),
    "呀": ("ya", "ah!"),
    "嘛": ("ma", "(obviously)"),
    "哦": ("ò", "oh"),
    "嗯": ("ǹg", "mm"),
    "们": ("men", "(pl.)"),
    "們": ("men", "(pl.)"),
    "个": ("gè", "(one)"),
    "些": ("xiē", "some"),
    "这": ("zhè", "this"),
    "那": ("nà", "that"),
    "哪": ("nǎ", "which"),
    "这里": ("", "here"),
    "那里": ("", "there"),
    "这儿": ("", "here"),
    "那儿": ("", "there"),
    "哪里": ("", "where"),
    "这个": ("", "this"),
    "那个": ("", "that"),
    "这样": ("", "like this"),
    "那样": ("", "like that"),
    "就": ("jiù", "then"),
    "太": ("tài", "too"),
    "很": ("hěn", "very"),
    "都": ("dōu", "all"),
    "也": ("yě", "also"),
    "还": ("hái", "still"),
    "又": ("yòu", "again"),
    "再": ("zài", "again"),
    "才": ("cái", "only then"),
    "更": ("gèng", "more"),
    "最": ("zuì", "most"),
    "不": ("bù", "not"),
    "没": ("méi", "not have"),
    "没有": ("", "don't have"),
    "别": ("bié", "don't"),
    "会": ("huì", "will / can"),
    "要": ("yào", "want / will"),
    "想": ("xiǎng", "want / think"),
    "能": ("néng", "can"),
    "可以": ("", "can"),
    "应该": ("", "should"),
    "必须": ("", "must"),
    "我": ("wǒ", "I"),
    "你": ("nǐ", "you"),
    "您": ("nín", "you (pol.)"),
    "他": ("tā", "he"),
    "她": ("tā", "she"),
    "它": ("tā", "it"),
    "我们": ("", "we"),
    "你们": ("", "you (pl.)"),
    "他们": ("", "they"),
    "她们": ("", "they"),
    "咱们": ("", "we (incl.)"),
    "自己": ("", "oneself"),
    "大家": ("", "everyone"),
    "什么": ("", "what"),
    "怎么": ("", "how"),
    "怎么样": ("", "how about"),
    "为什么": ("", "why"),
    "谁": ("shéi", "who"),
    "多少": ("", "how many"),
    "几": ("jǐ", "how many"),
    "觉得": ("", "feel / think"),
    "知道": ("", "know"),
    "明白": ("", "understand"),
    "认为": ("", "believe"),
    "喜欢": ("", "like"),
    "叫": ("jiào", "call"),
    "说": ("shuō", "say"),
    "看": ("kàn", "look"),
    "去": ("qù", "go"),
    "来": ("lái", "come"),
    "有": ("yǒu", "have"),
    "给": ("gěi", "give / for"),
    "和": ("hé", "and"),
    "跟": ("gēn", "with"),
    "对": ("duì", "right / to"),
    "从": ("cóng", "from"),
    "到": ("dào", "to / arrive"),
    "因为": ("", "because"),
    "所以": ("", "so"),
    "但是": ("", "but"),
    "可是": ("", "but"),
    "如果": ("", "if"),
    "虽然": ("", "although"),
    "已经": ("", "already"),
    "现在": ("", "now"),
    "一直": ("", "always"),
    "还是": ("", "or / still"),
    "或者": ("", "or"),
    "然后": ("", "then"),
    "一下": ("", "a bit"),
    "一点": ("", "a little"),
    "一样": ("", "same"),
    "真的": ("", "really"),
    "好": ("hǎo", "good"),
    "对不起": ("", "sorry"),
    "谢谢": ("", "thanks"),
    "没关系": ("", "no problem"),
    # -- Top-1000 character tuning: gloss = meaning the character carries inside words
    #    (学生 "study life"); "(name)" = mostly used to spell foreign names
    "子": ("zǐ", "child"),
    "生": ("shēng", "life"),
    "儿": ("ér", "child"),
    "气": ("qì", "air"),
    "电": ("diàn", "electric"),
    "利": ("lì", "benefit"),
    "之": ("zhī", "'s / of"),
    "主": ("zhǔ", "main"),
    "道": ("dào", "way"),
    "理": ("lǐ", "reason"),
    "里": ("lǐ", "inside"),
    "合": ("hé", "join"),
    "日": ("rì", "day"),
    "亚": ("yà", "Asia"),
    "语": ("yǔ", "language"),
    "城": ("chéng", "city"),
    "点": ("diǎn", "point"),
    "阿": ("ā", "(prefix)"),
    "阳": ("yáng", "sun"),
    "经": ("jīng", "pass through"),
    "字": ("zì", "word"),
    "科": ("kē", "subject"),
    "管": ("guǎn", "manage"),
    "同": ("tóng", "same"),
    "业": ("yè", "business"),
    "场": ("chǎng", "place"),
    "然": ("rán", "so"),
    "单": ("dān", "single"),
    "代": ("dài", "generation"),
    "度": ("dù", "degree"),
    "关": ("guān", "close"),
    "员": ("yuán", "member"),
    "热": ("rè", "hot"),
    "保": ("bǎo", "protect"),
    "包": ("bāo", "bag"),
    "原": ("yuán", "original"),
    "号": ("hào", "number"),
    "形": ("xíng", "shape"),
    "解": ("jiě", "solve"),
    "话": ("huà", "speech"),
    "王": ("wáng", "king"),
    "华": ("huá", "China"),
    "米": ("mǐ", "rice"),
    "以": ("yǐ", "by"),
    "应": ("yīng", "should"),
    "期": ("qī", "period"),
    "产": ("chǎn", "produce"),
    "卡": ("kǎ", "card"),
    "干": ("gàn", "do"),
    "素": ("sù", "element"),
    "表": ("biǎo", "surface"),
    "联": ("lián", "unite"),
    "所": ("suǒ", "place"),
    "部": ("bù", "part"),
    "落": ("luò", "fall"),
    "雀": ("què", "sparrow"),
    "约": ("yuē", "about"),
    "游": ("yóu", "travel"),
    "接": ("jiē", "connect"),
    "质": ("zhì", "quality"),
    "复": ("fù", "again"),
    "核": ("hé", "core"),
    "满": ("mǎn", "full"),
    "程": ("chéng", "journey"),
    "步": ("bù", "step"),
    "圣": ("shèng", "holy"),
    "朝": ("cháo", "toward"),
    "弹": ("dàn", "bullet"),
    "层": ("céng", "layer"),
    "细": ("xì", "thin"),
    "汉": ("hàn", "Chinese"),
    "术": ("shù", "skill"),
    "背": ("bèi", "back"),
    "影": ("yǐng", "shadow"),
    "伯": ("bó", "uncle"),
    "团": ("tuán", "group"),
    "剂": ("jì", "agent"),
    "虫": ("chóng", "insect"),
    "临": ("lín", "near"),
    "瓦": ("wǎ", "tile"),
    "周": ("zhōu", "week"),
    "灵": ("líng", "spirit"),
    "组": ("zǔ", "group"),
    "导": ("dǎo", "guide"),
    "先": ("xiān", "first"),
    "次": ("cì", "time(s)"),
    "烟": ("yān", "smoke"),
    "钱": ("qián", "money"),
    "其": ("qí", "its"),
    "航": ("háng", "navigate"),
    "切": ("qiē", "cut"),
    "种": ("zhǒng", "kind"),
    "现": ("xiàn", "now"),
    "班": ("bān", "class"),
    "鬼": ("guǐ", "ghost"),
    "绝": ("jué", "absolutely"),
    "望": ("wàng", "look"),
    "型": ("xíng", "type"),
    "领": ("lǐng", "lead"),
    "查": ("chá", "check"),
    "功": ("gōng", "merit"),
    "派": ("pài", "faction"),
    "队": ("duì", "team"),
    "佛": ("fó", "Buddha"),
    "态": ("tài", "state"),
    "济": ("jì", "help"),
    "照": ("zhào", "shine"),
    "志": ("zhì", "will"),
    "职": ("zhí", "job"),
    "户": ("hù", "household"),
    "码": ("mǎ", "code"),
    "怪": ("guài", "strange"),
    "欧": ("ōu", "Europe"),
    "称": ("chēng", "call"),
    "牌": ("pái", "brand"),
    "便": ("biàn", "convenient"),
    "告": ("gào", "tell"),
    "考": ("kǎo", "test"),
    "莺": ("yīng", "oriole"),
    "戏": ("xì", "drama"),
    "故": ("gù", "reason"),
    "登": ("dēng", "climb"),
    "乡": ("xiāng", "village"),
    "由": ("yóu", "from"),
    "奶": ("nǎi", "milk"),
    "店": ("diàn", "shop"),
    "楼": ("lóu", "building"),
    "诺": ("nuò", "promise"),
    "规": ("guī", "rule"),
    "第": ("dì", "(ordinal)"),
    "属": ("shǔ", "belong"),
    "录": ("lù", "record"),
    "脉": ("mài", "pulse"),
    "销": ("xiāo", "sell"),
    "专": ("zhuān", "special"),
    "胞": ("bāo", "cell"),
    "显": ("xiǎn", "show"),
    "猫": ("māo", "cat"),
    "园": ("yuán", "garden"),
    "若": ("ruò", "if"),
    "唐": ("táng", "Tang"),
    "镇": ("zhèn", "town"),
    "峰": ("fēng", "peak"),
    "森": ("sēn", "forest"),
    "版": ("bǎn", "edition"),
    "什": ("shén", "what"),
    "席": ("xí", "seat"),
    "钟": ("zhōng", "clock"),
    "斯": ("sī", "(name)"),
    "尔": ("ěr", "(name)"),
    "克": ("kè", "(name)"),
    "巴": ("bā", "(name)"),
    "罗": ("luó", "(name)"),
    "尼": ("ní", "(name)"),
    "萨": ("sà", "(name)"),
    "伊": ("yī", "(name)"),
    "洛": ("luò", "(name)"),
    "勒": ("lè", "(name)"),
    "莱": ("lái", "(name)"),
    "玛": ("mǎ", "(name)"),
    "姆": ("mǔ", "(name)"),
    "埃": ("āi", "(name)"),
    "迪": ("dí", "(name)"),
    "曼": ("màn", "(name)"),
    "赫": ("hè", "(name)"),
    "苏": ("sū", "(name)"),
    "奥": ("ào", "(name)"),
    "鲁": ("lǔ", "(name)"),
}


_INNER_PAREN_RE = re.compile(r"\(([^()]*)\)")
_TAIL_WORDS = frozenset(
    ("a", "an", "the", "to", "of", "for", "in", "on", "with", "and", "or",
     "at", "by", "from", "as", "one's")
)


def _strip_sense(s: str) -> str:
    s = _FILLER_RE.sub("", s)
    s = _WS_RE.sub(" ", s).strip(" ,;:.-")
    low = s.lower()
    if low.startswith("lit. "):
        return _strip_sense(s[5:])
    if low.startswith("to "):
        s = s[3:]
    elif low.startswith("not to "):
        s = "not " + s[7:]
    return s.strip(" ,;:.-")


def _cap(s: str) -> str:
    """Cut to MAX_SHORT at a word boundary, never ending on a dangling function word."""
    if len(s) <= MAX_SHORT:
        return s
    words = s[: MAX_SHORT + 1].split(" ")[:-1]
    while words and words[-1].lower().strip(",;:") in _TAIL_WORDS:
        words.pop()
    out = " ".join(words).rstrip(" ,;:.-/")
    if out.count("(") > out.count(")"):
        out = out[: out.rfind("(")].rstrip(" ,;:.-/")
    return out if len(out) >= 3 else s[:MAX_SHORT].rstrip()


def compress_gloss(full_gloss: str) -> str:
    """Return a single compact sense from a ';'-joined CC-CEDICT gloss (or '')."""
    if not full_gloss:
        return ""
    senses = full_gloss.split(";")
    for chunk in senses:
        # Drop (...) notes BEFORE splitting on ',' so commas inside notes can't split a sense
        body = _PAREN_RE.sub("", chunk)
        candidates: list[str] = []
        for piece in body.split(","):
            raw = piece.strip()
            if not raw or _JUNK_SENSE_RE.match(raw) or _CJK_RE.search(raw):
                continue
            cleaned = _strip_sense(raw)
            if len(cleaned) >= 2 and any(c.isalpha() for c in cleaned):
                candidates.append(cleaned)
        if candidates:
            if len(candidates[0]) <= MAX_SHORT:
                return candidates[0]
            fits = [c for c in candidates[:3] if len(c) <= MAX_SHORT]
            return min(fits, key=len) if fits else _cap(candidates[0])
    # Sense that is nothing but a note, e.g. "(ape)", "(exclamatory particle)"
    for chunk in senses:
        if _PAREN_RE.sub("", chunk).strip(" ,;:.-"):
            continue
        inner = _INNER_PAREN_RE.findall(chunk)
        if inner:
            c = _strip_sense(inner[0])
            if c and not _CJK_RE.search(c) and not _JUNK_SENSE_RE.match(c):
                return "(" + _cap(c)[: MAX_SHORT - 2] + ")"
    return ""


_REF_TARGET_RE = re.compile(r"(?:form of|variant of|same as|see(?: also)?)\s*([\u4e00-\u9fff|]+)")


def referenced_words(full_gloss: str) -> list[str]:
    """Hanzi a 'variant of X|Y' / 'see X|Y' sense points to (both trad and simp forms)."""
    m = _REF_TARGET_RE.search(full_gloss or "")
    return [w for w in m.group(1).split("|") if w] if m else []
