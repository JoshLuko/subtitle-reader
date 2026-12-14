"""End-to-end verification tests for Subtitle Reader."""

from __future__ import annotations

import os
import sys
import tempfile
import time

# Ensure repo root is on sys.path and run Qt offscreen
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core import preload  # noqa: F401, E402
import numpy as np  # noqa: E402

from core.capture import Rect  # noqa: E402
from core.dictionary import PersonalDictionary  # noqa: E402
from core.gate import ChangeGate  # noqa: E402
from core.glossary import shared_glossary  # noqa: E402
from core.region import RegionManager  # noqa: E402
from core.rules import (  # noqa: E402
    clean_line,
    is_player_ui,
    known_word_ratio,
    stitch_wrapped_hyphens,
)
from core.static import OcrBox, StaticFilter, SubtitleProfile  # noqa: E402
from core.stream import SubtitleStream  # noqa: E402


def test_glossary():
    t0 = time.perf_counter()
    g = shared_glossary()
    g.ensure()
    ms = (time.perf_counter() - t0) * 1000.0
    assert ms < 1000.0, f"Glossary load too slow: {ms:.1f}ms"

    # yo <-> e folding
    e1 = g.lookup("еще")
    assert e1 is not None and e1.bare == "ещё" and e1.short_gloss
    e2 = g.lookup("все")
    assert e2 is not None and e2.short_gloss
    # Aspect partner
    assert g.aspect_partner("сделать") == "делать" or g.aspect_partner("делать") == "сделать"
    # Bundled English wordlist
    assert g.is_english("explorer")
    assert g.is_english("telegram")
    assert g.is_english("josh")
    # Supplemental & morphological fallback glosses (with proper-noun protection)
    from core.rules import get_morph
    m = get_morph()
    assert g.lookup_with_morph("наш", m) is not None
    assert g.lookup_with_morph("ваш", m) is not None
    assert g.lookup_with_morph("короче", m) is not None
    assert g.lookup_with_morph("деньга", m) is not None
    assert g.lookup_with_morph("горизонтально", m) is not None
    assert g.lookup_with_morph("объединиться", m) is not None
    assert g.lookup_with_morph("ростов", m) is None  # proper noun must not falsely match рост
    assert g.lookup_with_morph("дима", m) is None

    # Homograph overrides & dirty-TSV cleanups ("cane toad", "mulberry fruit", "gapirish", stutters)
    assert "cane toad" not in g.lookup("ага").short_gloss and "aha" in g.lookup("ага").short_gloss
    assert "become" in g.lookup("стать").short_gloss
    assert g.lookup("тут").short_gloss == "here"
    assert "grass snake" not in g.lookup("уж").short_gloss
    assert "there is" in g.lookup("есть").short_gloss
    assert "gapirish" not in g.lookup("говорить").short_gloss
    assert g.lookup("на").short_gloss == "on"
    assert g.lookup("вы").short_gloss == "you"
    assert "bequeath" not in g.lookup_with_morph("отписаться", m).short_gloss
    assert "brow" not in g.lookup_with_morph("чел", m).short_gloss
    print(f"  [OK] glossary ({ms:.0f}ms load)")


def test_deterministic_rules():
    # Embedded digits inside Cyrillic words
    assert clean_line("3наю 6ыло 4то п0ка") == "Знаю было что пока"
    # Standalone numbers / tech tokens stay untouched
    assert "2024" in clean_line("В 2024 году")
    # Russian orthography laws
    assert clean_line("ьыл") == "был"
    assert clean_line("жыть") == "жить"
    # Homoglyph & Ukrainian-letter repair
    assert clean_line("прівет") == "привет"
    assert clean_line("футбоlка") == "футболка"
    # Mixed Russian + English preserved cleanly
    mixed = clean_line("Я смотрю Telegram и Ехрlогег")
    assert "Telegram" in mixed and "Explorer" in mixed, f"Got: {mixed}"
    josh = clean_line("Меня зовут Josh")
    assert josh == "Меня зовут Josh", f"Got: {josh}"
    # Out-of-vocab English proper nouns & acronyms stay English (zero collateral damage)
    assert "Substack" in clean_line("Я читаю Substack")
    assert clean_line("Это AGI и MCP на CPU") == "Это AGI и MCP на CPU"
    # Real standup regressions: all-twin Russian word, math symbol, glued lead/trail, case/punct
    assert clean_line("небольшое её nricytctbie.") == "небольшое её присутствие."
    assert clean_line(">> \u2203то") == ">> Это"
    assert clean_line("Язакину всюжизнь такэто возрастдля") == "Я закину всю жизнь так это возраст для"
    assert clean_line("ТаМ , ,эТо *знь тусовки. S") == "Там, это знь тусовки."
    # Glued preposition splitting & trailing glued 'и'
    assert clean_line("вдоме незнаю") == "в доме не знаю"
    assert clean_line("несовершенностии даровать") == "несовершенности и даровать"
    # Split-word fusing (including stray mid-word cap) & stray leading dot / 1-char specks
    assert clean_line("пр ивет") == "привет"
    assert clean_line("друг Гом") == "другом"
    assert clean_line("Gloria. .Мы приходим Ц") == "Gloria. Мы приходим"
    assert clean_line("Во -первых ,я знаю") == "Во-первых, я знаю"
    assert clean_line("этой цели. По]") == "этой цели. По"
    assert clean_line("множество (различных путей") == "множество различных путей"
    # "Ara." homoglyph & URL domain protection (.com must never become сом = sheat-fish)
    assert clean_line("Ara.") == "Ага."
    assert clean_line("Смотри на google.com и youtube.coм") == "Смотри на google.com и youtube.com"
    from core.rules import lemmatize
    assert lemmatize("ладно") == "ладно"
    assert lemmatize("вайб") == "вайб"
    assert lemmatize("суть") == "суть"
    assert lemmatize("род") == "род"
    assert lemmatize("боковой") == "боковой"
    assert lemmatize("стоим") == "стоять"
    assert lemmatize("черт") == "чёрт"
    # Cross-line hyphen stitching
    assert stitch_wrapped_hyphens("пере-\nговоры") == "переговоры"
    # Player UI filtering
    assert is_player_ui("12:34 / 1:23:45")
    assert is_player_ui("CC")
    assert not is_player_ui("Привет мир")
    # Known word ratio
    assert known_word_ratio("Я знаю этот дом") == 1.0
    assert known_word_ratio("фжщзхц") == 0.0
    print("  [OK] deterministic rules")


def test_hotspot_and_manual_controls():
    mon = Rect(0, 0, 1920, 1080)
    with tempfile.TemporaryDirectory() as td:
        mgr = RegionManager(mon, settings_path=os.path.join(td, "settings.json"))
        assert mgr.current_rect is not None

        # Explicit X/Y/W/H set & 15px D-pad nudge
        applied = mgr.set_manual(Rect(100, 880, 1600, 140))
        assert applied == Rect(100, 880, 1600, 140)
        r_nudged = mgr.nudge(15, -15)
        assert r_nudged == Rect(115, 865, 1600, 140)

        # Re-open from settings.json restores exact shared rect
        mgr2 = RegionManager(mon, settings_path=os.path.join(td, "settings.json"))
        assert mgr2.current_rect == r_nudged
    print("  [OK] fixed X/Y/W/H targeting box + 15px D-pad persistence")


def test_change_gate_and_static():
    gate = ChangeGate()
    blank = np.zeros((120, 800, 4), dtype=np.uint8)
    v0 = gate.evaluate(blank, now=1.0)
    assert not v0.should_ocr

    # Draw high-contrast fake text bars (BGRA)
    img1 = np.zeros((120, 800, 4), dtype=np.uint8)
    for x in range(100, 600, 24):
        img1[40:80, x : x + 12, :3] = 255
    t0 = time.perf_counter()
    v1 = gate.evaluate(img1, now=2.0)
    gate_ms = (time.perf_counter() - t0) * 1000.0
    assert v1.should_ocr and v1.reason == "appeared"
    gate.accept(v1.edges, had_text=True, now=2.0)

    # Identical frame -> held (skipped)
    v2 = gate.evaluate(img1, now=2.1)
    assert not v2.should_ocr and v2.reason == "held"

    # Moving stage background in empty side margins does NOT trigger false OCR (Reference Recall)
    img_bg = img1.copy()
    for x in range(10, 80, 12):
        img_bg[20:100, x : x + 6, :3] = 200
    v_bg = gate.evaluate(img_bg, now=2.15)
    assert not v_bg.should_ocr and v_bg.reason == "held", f"Background motion fired gate: {v_bg.reason}"

    # Different text -> fires immediately
    img2 = np.zeros((120, 800, 4), dtype=np.uint8)
    for x in range(140, 720, 32):
        img2[55:95, x : x + 16, :3] = 255
    v3 = gate.evaluate(img2, now=2.2)
    assert v3.should_ocr

    # Textured background with NO subtitle (had_text=False) followed by:
    #   a) identical/panning non-text scene shapes -> stays asleep (NO blank-read burst!)
    #   b) a real subtitle appearing in center -> fires immediately!
    bg_only = np.zeros((125, 1800, 4), dtype=np.uint8)
    bg_only[:, 300:420, :3] = 210
    bg_only[25:105, 1100:1260, :3] = 90
    assert not gate.evaluate(bg_only, now=2.8).should_ocr, "Scene pillars falsely triggered blank OCR!"

    tex_bg = np.zeros((120, 800, 4), dtype=np.uint8)
    for x in range(20, 140, 16):
        tex_bg[10:110, x : x + 8, :3] = 180
    v_bg0 = gate.evaluate(tex_bg, now=3.0)
    gate.accept(v_bg0.edges, had_text=False, now=3.0, strokes=v_bg0.strokes, frame_shape=(120, 800))
    # Subsequent frames of that same rejected texture must NOT fire a 2nd blank/rejected read!
    assert not gate.evaluate(tex_bg, now=3.2).should_ocr
    assert not gate.evaluate(tex_bg, now=15.0).should_ocr

    bg_plus_sub = tex_bg.copy()
    for x in range(250, 620, 20):
        bg_plus_sub[40:80, x : x + 10, :3] = 255
    v_sub = gate.evaluate(bg_plus_sub, now=15.1)
    assert v_sub.should_ocr, "New subtitle on textured had_text=False background was missed!"

    # Short 140px subtitle ('我爸') inside wide 1800x125 box with heavy background motion beside it:
    #   - Stays held (even 1 hour later, zero blind refresh!)
    #   - Wakes up immediately ("grew") when rolling words append to the right!
    wide_f1 = np.zeros((125, 1800, 4), dtype=np.uint8)
    for x in range(820, 950, 14):
        wide_f1[45:85, x : x + 6, :3] = 255
    vw1 = gate.evaluate(wide_f1, now=20.0)
    assert vw1.should_ocr
    gate.accept(
        vw1.edges,
        had_text=True,
        now=20.0,
        strokes=vw1.strokes,
        text_rects=[(815, 42, 955, 88)],
        frame_shape=(125, 1800),
    )
    wide_pan = wide_f1.copy()
    wide_pan[:, 100:500, :3] = 190
    wide_pan[15:115, 1200:1680, :3] = 140
    vw_pan = gate.evaluate(wide_pan, now=3620.0)
    assert not vw_pan.should_ocr and vw_pan.reason == "held", f"Wide background pan or timer fired: {vw_pan}"

    wide_grow = wide_pan.copy()
    for x in range(980, 1180, 14):
        wide_grow[45:85, x : x + 6, :3] = 255
    vw_grow = gate.evaluate(wide_grow, now=3620.3)
    assert vw_grow.should_ocr and vw_grow.reason == "grew"

    # True ink height measurement ignores uneven DBNet unclip padding (78px padded 2-char vs 46px 14-char)
    from core.ocr import _measure_ink_height
    canvas = np.zeros((120, 900), dtype=np.uint8)
    for x in range(60, 130, 12):
        canvas[42:78, x : x + 5] = 250  # 36px true glyph ink inside a 78px-tall padded box!
    for x in range(200, 760, 12):
        canvas[42:78, x : x + 5] = 250  # 36px true glyph ink inside a 46px-tall tight box!
    h_short = _measure_ink_height(canvas, 50, 20, 140, 98, fallback_h=78.0)
    h_long = _measure_ink_height(canvas, 195, 37, 770, 83, fallback_h=46.0)
    assert abs(h_short - 36.0) <= 2.0 and abs(h_long - 36.0) <= 2.0, f"ink_h mismatch: {h_short} vs {h_long}"

    # Pure text-identity StaticFilter: zero spatial no-look zones!
    sf = StaticFilter()
    logo = OcrBox(10, 10, 120, 40, "CHANNEL1", 0.92)
    assert len(sf.filter([logo], 0, 0, now=0.0)) == 1
    assert len(sf.filter([logo], 0, 0, now=10.5)) == 0
    # Even a low-score 1-word subtitle on the EXACT SAME PIXELS passes immediately on frame 1!
    short_sub = OcrBox(12, 12, 65, 38, "Да", 0.50)
    assert len(sf.filter([short_sub], 0, 0, now=10.6)) == 1, "Static lock interfered with new subtitle!"
    # While the static logo string itself stays suppressed
    assert len(sf.filter([logo], 0, 0, now=10.7)) == 0

    # Paused multi-word & 2-word Russian subtitles stay >12s without ever locking!
    paused = OcrBox(100, 20, 600, 60, "Это настоящий русский текст на экране", 0.95)
    sf.filter([paused], 0, 0, now=12.0)
    assert len(sf.filter([paused], 0, 0, now=25.0)) == 1
    two_w = OcrBox(100, 20, 420, 60, "ГОВОРИТ ПО-ИСПАНСКИ", 0.97)
    sf.filter([two_w], 0, 0, now=26.0)
    assert len(sf.filter([two_w], 0, 0, now=40.0)) == 1

    # Recurring non-subtitle text overwritten by different text in between resets its track!
    tag = OcrBox(100, 20, 300, 60, "XYZTAG", 0.95)
    other = OcrBox(100, 20, 300, 60, "ДРУГОЙ", 0.95)
    sf.filter([tag], 0, 0, now=50.0)
    sf.filter([other], 0, 0, now=54.0)
    assert len(sf.filter([tag], 0, 0, now=61.0)) == 1, "Track survived intervening different text!"

    # Progressive-convergence glyph-style SubtitleProfile (stroke width + text colour + tilt):
    import cv2
    from core.style import BoxStyle, box_style

    def _mk_style(
        thickness: int,
        fg_bgr: tuple[int, int, int],
        bg_bgr: tuple[int, int, int] = (245, 245, 245),
        scale: float = 1.0,
    ) -> BoxStyle:
        canvas = np.full((130, 620, 3), bg_bgr, dtype=np.uint8)
        cv2.putText(canvas, "TestGlyph", (30, 88), cv2.FONT_HERSHEY_SIMPLEX, scale, fg_bgr, thickness, cv2.LINE_AA)
        return box_style(canvas, 20, 20, 580, 110)

    sub_style = _mk_style(4, (20, 25, 20), (245, 245, 245), scale=1.0)
    bad_style = _mk_style(1, (180, 210, 40), (30, 30, 30), scale=0.45)

    # 1. Flood of 12 cardioid/beamforming chart ticks BEFORE any subtitle NEVER teaches the gate!
    prof = SubtitleProfile()
    chart_noise = [
        OcrBox(x * 50, 10, x * 50 + 40, 26, lbl, 0.95, font_h=16.0, tilt_deg=0.0, style=bad_style)
        for x, lbl in enumerate(
            ["0 dB", "-3 dB", "-6 dB", "90°", "180°", "270°", "Cardioid", "1 kHz", "2 kHz", "4 kHz", "Polar", " Beam"]
        )
    ]
    prof.filter(chart_noise)
    assert prof.mode_height is None, "Chart labels hijacked SubtitleProfile!"

    # 2. Ten real Russian subtitle lines converge the style gate (~34px informational mode_height)
    train_lines = [
        ("Это фазированная антенная решетка", 34.0),
        ("Диаграмма направленности кардиоиды", 35.0),
        ("Посмотрим на график усиления", 34.0),
        ("Здесь хорошо видно основной сигнал", 34.0),
        ("Давайте проверим работу микрофона", 35.0),
        ("Сейчас звук идет прямо в центр", 34.0),
        ("Попробуем повернуть источник звука", 34.0),
        ("Обратите внимание на уровень шума", 35.0),
        ("Второй канал работает абсолютно чисто", 34.0),
        ("Система полностью готова к записи", 34.0),
    ]
    for line, h in train_lines:
        prof.filter([OcrBox(200, 80, 900, 80 + h, line, 0.96, font_h=h, tilt_deg=0.4, style=sub_style)])
    assert prof.converged and prof.mode_height is not None and 33.5 <= prof.mode_height <= 35.0

    # 3. Converged style + tilt check:
    #    - Keeps Russian subtitle AND inline English ("Quad-RF") matching caption stroke/colour
    #    - Drops wrong-stroke/wrong-colour chart labels, tiny <10px specks, & 8° tilted shirt text!
    mixed_frame = [
        OcrBox(220, 80, 640, 114, "Работает с устройством", 0.96, font_h=34.0, tilt_deg=0.3, style=sub_style),
        OcrBox(650, 81, 790, 114, "Quad-RF", 0.95, font_h=33.0, tilt_deg=0.5, style=sub_style),
        OcrBox(100, 20, 160, 38, "-3 dB", 0.98, font_h=18.0, tilt_deg=0.0, style=bad_style),
        OcrBox(400, 30, 520, 38, "Частота", 0.94, font_h=8.0, tilt_deg=0.0, style=sub_style),
        OcrBox(300, 60, 500, 94, "НАДПИСЬ НА ФУТБОЛКЕ", 0.93, font_h=34.0, tilt_deg=8.0, style=sub_style),
    ]
    kept_texts = [b.text for b in prof.filter(mixed_frame)]
    assert kept_texts == ["Работает с устройством", "Quad-RF"], f"Unexpected kept boxes: {kept_texts}"

    # 4. Windowed / style change: 6 DISTINCT confident sentences failing the old style trigger relearn
    fs_style = _mk_style(1, (240, 240, 240), (15, 15, 15), scale=0.45)
    fs_lines = [
        "Теперь видео открыто на весь экран",
        "Второе предложение после смены размера",
        "Третья настоящая русская фраза тут",
        "Четвертая строка большого размера текста",
        "Пятое предложение для проверки режима",
        "Шестая фраза завершает переход экрана",
    ]
    for fs_txt in fs_lines:
        prof.filter([OcrBox(150, 80, 1100, 132, fs_txt, 0.97, font_h=52.0, tilt_deg=0.2, style=fs_style)])
    assert not prof.converged and prof.mode_height is None, "Failed to reset after 6 style misses!"
    print(f"  [OK] change gate ({gate_ms:.2f}ms/frame), text-only static filter & glyph-style profile")


def test_dictionary_and_quarantine():
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "dictionary.sqlite")
        d = PersonalDictionary(db_path=db_path)

        # Real words added, 1-off OCR garbage quarantined
        ch = d.add_from("Я сказал делать кжщфз")
        assert "сказать" in ch and "делать" in ch
        assert d.family("кжщфз") is None  # quarantined on 1st sighting!

        # 2nd sighting promotes quarantined word
        ch2 = d.add_from("кжщфз")
        assert d.family("кжщфз") is not None

        # Delta counting on replaced growing caption (no double count)
        d.add_from("Я сказал делать дома", replaced="Я сказал делать")
        assert d.family("сказать").tally == 1
        assert d.family("дом").tally == 1

        # Aspect / prefix family linking (valid verbs link; unrelated nouns like сесть->есть / сцена->цена do NOT)
        d.add_from("сделать")
        fam_sd = d.family("сделать")
        assert fam_sd is not None and fam_sd.prefix_base == "делать"
        d.add_from("есть сесть цена сцена")
        assert d.family("сесть").prefix_base == ""
        assert d.family("сцена").prefix_base == ""

        # Toggle Known & verify interlinear tokens
        assert d.toggle("дом") is True
        toks = d.tokenize_for_transcript("Мой дом красивый")
        by_lem = {t.lemma: t for t in toks[0] if t.is_russian}
        assert by_lem["дом"].known is True
        # Verify covering index is used by lemmas_for_form prefix search
        plan = " ".join(
            str(r[-1])
            for r in d.db.execute(
                "EXPLAIN QUERY PLAN SELECT DISTINCT lemma FROM forms "
                "WHERE replace(form, 'ё', 'е') >= 'дом' AND replace(form, 'ё', 'е') < 'дом\uffff'"
            )
        )
        assert "forms_fold_lemma" in plan, f"Expected covering index, got: {plan}"
        assert "дом" in d.lemmas_for_form("дом")
        d.close()

        # Verify v2 startup self-healing migration on legacy poisoned lemmas
        import sqlite3
        mig_path = os.path.join(td, "legacy.sqlite")
        conn = sqlite3.connect(mig_path)
        conn.execute("CREATE TABLE words (word TEXT PRIMARY KEY, known INTEGER NOT NULL DEFAULT 0, lemma TEXT, count INTEGER NOT NULL DEFAULT 1)")
        conn.execute("CREATE TABLE families (lemma TEXT PRIMARY KEY, known INTEGER NOT NULL DEFAULT 0, nforms INTEGER, tally INTEGER NOT NULL DEFAULT 0)")
        conn.execute("CREATE TABLE forms (lemma TEXT NOT NULL, form TEXT NOT NULL, PRIMARY KEY(lemma, form))")
        conn.execute("INSERT INTO words VALUES ('ладно', 0, 'ладный', 10), ('вайб', 0, 'вайба', 4), ('т', 0, 'так', 5), ('так', 1, 'так', 20)")
        conn.execute("INSERT INTO families VALUES ('ладный', 0, 1, 10), ('вайба', 0, 1, 4), ('так', 1, 2, 25), ('м', 0, 1, 8)")
        conn.commit()
        conn.close()

        d2 = PersonalDictionary(db_path=mig_path)
        assert d2.family("ладный") is None and d2.family("ладно").tally == 10
        assert d2.family("вайба") is None and d2.family("вайб").short_gloss == "vibe"
        assert d2.family("м") is None
        assert d2.family("так").tally == 20 and d2.family("так").known is True
        d2.close()
    print("  [OK] SQLite dictionary, quarantine, prefix-linking & gloss tokens")


def test_ui_headless():
    from PyQt5.QtWidgets import QApplication
    from core.worker import PipelineWorker, TranscriptEvent
    from ui.area_tint import AreaTintOverlay
    from ui.window import MainWindow

    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory() as td:
        mon = Rect(0, 0, 1920, 1080)
        settings_path = os.path.join(td, "settings.json")
        mgr = RegionManager(mon, settings_path=settings_path)
        d = PersonalDictionary(db_path=os.path.join(td, "dict.sqlite"))
        worker = PipelineWorker(mgr, d)
        tint = AreaTintOverlay(mgr.current_rect)
        win = MainWindow(worker, d, tint, mgr.current_rect, settings_path=settings_path)
        try:
            win.show()
            # Feed a subtitle event & toggle Interlinear Definitions
            ch = d.add_from("Привет мир, я хочу сказать")
            toks = d.tokenize_for_transcript("Привет мир, я хочу сказать")
            win._on_transcript_event(TranscriptEvent("new", "Привет мир, я хочу сказать", toks, ch, 42.0))
            win.btn_interlinear.setChecked(True)
            win.btn_area.setChecked(True)
            assert not win.controls.isHidden()
            assert win.transcript._interlinear is True

            # Test D-pad nudge via controls
            old_x = int(win.controls.ed_x.text())
            win.controls.nudged.emit(15, 0)
            assert int(win.controls.ed_x.text()) == old_x + 15

            # Toggle Known directly from transcript click
            win._on_transcript_word_clicked("привет")
            assert win.dictionary.is_known("привет") is True
            ru_count = win.dict_panel.tree.topLevelItemCount()
            assert ru_count >= 4

            # Override dict factories to isolated temp SQLite files so flips never touch real user DBs
            ru_db_path = os.path.join(td, "dict.sqlite")
            zh_db_path = os.path.join(td, "dict_zh.sqlite")
            from core.zh.dictionary import ChineseDictionary
            win._dict_factories = {
                "ru": lambda: PersonalDictionary(db_path=ru_db_path),
                "zh": lambda: ChineseDictionary(db_path=zh_db_path),
            }

            # Flip RU -> ZH: targeting box & all toolbar toggles stay 100% shared/unchanged,
            # while dictionary & transcript are 100% isolated!
            shared_rect_tuple = (
                int(win.controls.ed_x.text()),
                int(win.controls.ed_y.text()),
                int(win.controls.ed_w.text()),
                int(win.controls.ed_h.text()),
            )
            win.btn_known.setChecked(False)
            stale_epoch = win._epoch
            win.btn_lang.setChecked(True)
            app.processEvents()
            assert win.lang == "zh"
            assert win.worker.region_mgr.current_rect.as_tuple() == shared_rect_tuple
            assert (
                int(win.controls.ed_x.text()),
                int(win.controls.ed_y.text()),
                int(win.controls.ed_w.text()),
                int(win.controls.ed_h.text()),
            ) == shared_rect_tuple
            assert win.btn_area.isChecked() is True and not win.controls.isHidden()
            assert win.btn_interlinear.isChecked() is True and win.transcript._interlinear is True
            assert win.btn_known.isChecked() is False and win.dict_panel.show_known is False
            assert not hasattr(win.controls, "btn_auto"), "Auto Hotspot button still exists!"
            assert win.transcript._lang == "zh"
            assert win.transcript.plain_text() == ""
            assert win.dict_panel.tree.topLevelItemCount() == 0
            assert len(win.dict_panel._items) == 0
            assert win.dict_panel.counts() == (0, 0)

            # Stale in-flight signals from the old Russian worker epoch MUST be dropped!
            win._on_transcript_event(
                TranscriptEvent("new", "Старый русский хвост", toks, ["привет"], 10.0),
                epoch=stale_epoch,
            )
            win._on_dict_changed(["привет", "мир"], epoch=stale_epoch)
            assert win.transcript.plain_text() == ""
            assert win.dict_panel.tree.topLevelItemCount() == 0

            # Add Chinese subtitle + verify stacked Pinyin + tone-folded search
            zh_ch = win.dictionary.add_from("你好，朋友！")
            zh_toks = win.dictionary.tokenize_for_transcript("你好，朋友！")
            win._on_transcript_event(
                TranscriptEvent("new", "你好，朋友！", zh_toks, zh_ch, 35.0),
                epoch=win._epoch,
            )
            assert win.dict_panel.tree.topLevelItemCount() == 2
            assert set(win.dict_panel._items.keys()) == {"你好", "朋友"}
            win.dict_panel.search.setText("nihao")
            assert not win.dict_panel._items["你好"].isHidden()
            assert win.dict_panel._items["朋友"].isHidden()

            # Nudge targeting box in ZH -> shared box carries straight back to RU!
            win.controls.nudged.emit(0, -15)
            zh_nudged_tuple = win.worker.region_mgr.current_rect.as_tuple()
            assert zh_nudged_tuple[1] == shared_rect_tuple[1] - 15

            # Rapid flip ZH -> RU -> ZH -> RU: zero duplicates, search cleared, shared rect & toggles preserved!
            win.btn_lang.setChecked(False)
            app.processEvents()
            assert win.lang == "ru"
            assert win.worker.region_mgr.current_rect.as_tuple() == zh_nudged_tuple
            assert int(win.controls.ed_y.text()) == zh_nudged_tuple[1]
            assert win.btn_known.isChecked() is False
            assert win.dict_panel.search.text() == ""
            assert win.dict_panel.tree.topLevelItemCount() == ru_count
            assert "你好" not in win.dict_panel._items
            assert "привет" in win.dict_panel._items

            win.btn_lang.setChecked(True)
            app.processEvents()
            assert win.lang == "zh"
            assert win.dict_panel.tree.topLevelItemCount() == 2
            assert set(win.dict_panel._items.keys()) == {"你好", "朋友"}

            win.btn_lang.setChecked(False)
            app.processEvents()
            assert win.lang == "ru"
            assert win.dict_panel.tree.topLevelItemCount() == ru_count

            # Collapsible diagnostics ticker: 0 Hz timer when collapsed, active only when open!
            import logging
            from core.worker import DiagEvent
            assert win.diag_strip.isHidden() and not win.diag_strip._timer.isActive()
            win.btn_diag.setChecked(True)
            app.processEvents()
            assert win.btn_diag.text() == "▾"
            assert not win.diag_strip.isHidden() and win.diag_strip._timer.isActive()

            # Verify worker._emit_diag writes synced diagnostics.log & emits exact char stacks
            diag_records: list[str] = []

            class _MemHandler(logging.Handler):
                def emit(self, record):
                    diag_records.append(self.format(record))

            mh = _MemHandler()
            mh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            dlog = logging.getLogger("russian_v3.diag")
            dlog.setLevel(logging.INFO)
            dlog.addHandler(mh)
            try:
                b_kept = OcrBox(100, 80, 320, 114, "你好 JOHN", 0.96, font_h=34.0)
                b_rej = OcrBox(20, 10, 90, 28, "-3 dB 90", 0.91, font_h=18.0)
                win.worker.lang = "zh"
                win.worker._emit_diag(
                    outcome="new",
                    ocr_ms=185.0,
                    started_mono=100.0,
                    cleaned_rows=["你好 JOHN"],
                    surviving_ids={id(b_kept)},
                    all_boxes=[b_kept, b_rej],
                    min_conf=0.96,
                    ratio=1.0,
                )
                assert len(diag_records) == 1 and "tgt=2 lat=4 rej=6" in diag_records[0]
            finally:
                dlog.removeHandler(mh)

            # Verify ticker card stack: [ms, tgt, lat, -rej, wait] + frozen gap + thousands-of-seconds live wait
            t_base = time.monotonic()
            win._on_diag_event(
                DiagEvent("zh", "new", 229.0, 2, 4, 6, t_base - 4000.0, t_base - 3999.77, 34.0, "你好 JOHN", ("-3dB (18px): style",)),
                epoch=win._epoch,
            )
            win._on_diag_event(
                DiagEvent("zh", "new", 310.0, 22, 0, 0, t_base - 3987.77, t_base - 3987.46, 34.0, "第二行字幕", ()),
                epoch=win._epoch,
            )
            cards = list(win.diag_strip.tape._cards)
            assert len(cards) == 2
            assert (cards[0].ms_str, cards[0].tgt_str, cards[0].lat_str, cards[0].rej_str, cards[0].wait_str) == (
                "229ms", "2", "4 lat", "-6 rej", "12.0s"
            )
            assert cards[1].ms_str == "310ms" and cards[1].tgt_str == "22" and cards[1].lat_str == "" and cards[1].rej_str == ""
            assert cards[1].wait_str.endswith("s") and float(cards[1].wait_str[:-1]) >= 3985.0

            # Consecutive blank reads stack onto ONE card (×N) until ANY non-blank read arrives!
            for k in range(5):
                win._on_diag_event(
                    DiagEvent("zh", "blank", 80.0 + k, 0, 0, 0, t_base - 20.0 + k, t_base - 19.9 + k, 34.0, "", ()),
                    epoch=win._epoch,
                )
            cards_b = list(win.diag_strip.tape._cards)
            assert len(cards_b) == 3, f"Blank reads failed to stack: {len(cards_b)}"
            assert cards_b[2].outcome == "blank" and cards_b[2].blank_hits == 5 and cards_b[2].lat_str == "×5"

            # A rejected read (0 kept, >0 rej) breaks the blank streak onto its own card!
            win._on_diag_event(
                DiagEvent("zh", "rejected", 140.0, 0, 0, 4, t_base - 10.0, t_base - 9.86, 34.0, "", ("AMTA (155px): style",)),
                epoch=win._epoch,
            )
            # Followed by 2 more blanks -> stacks into a fresh ×2 card
            win._on_diag_event(
                DiagEvent("zh", "blank", 70.0, 0, 0, 0, t_base - 8.0, t_base - 7.93, 34.0, "", ()),
                epoch=win._epoch,
            )
            win._on_diag_event(
                DiagEvent("zh", "blank", 75.0, 0, 0, 0, t_base - 7.0, t_base - 6.92, 34.0, "", ()),
                epoch=win._epoch,
            )
            cards_after = list(win.diag_strip.tape._cards)
            assert len(cards_after) == 5
            assert cards_after[2].lat_str == "×5" and cards_after[2].wait_str == "9.90s"
            assert cards_after[3].outcome == "rejected" and cards_after[3].rej_str == "-4 rej"
            assert cards_after[4].outcome == "blank" and cards_after[4].lat_str == "×2"

            # Collapsing immediately stops the 1 Hz timer again
            win.btn_diag.setChecked(False)
            app.processEvents()
            assert win.btn_diag.text() == "▸" and not win.diag_strip._timer.isActive()
        finally:
            win.close()
            app.processEvents()
    print("  [OK] headless Qt UI (interlinear, dictionary, RU<->ZH flips & lean ticker tape)")


def test_subtitle_stream():
    s = SubtitleStream()
    entries: list[str] = []
    counted: list[str] = []

    def push(t: float, conf: float, txt: str):
        for u in s.feed(txt, conf, known_word_ratio(txt), t):
            counted.extend(u.new_dict_words)
            if u.action == "dict_only":
                continue
            if u.action == "replace" and entries:
                entries[-1] = u.text
            else:
                entries.append(u.text)

    # 1. Word-by-word YouTube rolling captions with 1-letter OCR typos, mid-scroll glitches,
    #    and half-typed trailing tokens collapse into clean non-duplicated text.
    push(0.0, 0.96, "«Через Него, с Ним и в Нем», то\nесть через Иисуса, с Иисусом,")
    push(0.4, 0.95, "есть через Йисуса, с Иисусом, в")  # 1-letter typo Йисуса must NOT duplicate!
    push(0.9, 0.94, "есть через Иисуса, с Иисусом, в\nИисусе.")
    push(1.3, 0.57, "Иисусе. Вся слава Отцу в\nТОГО Духа.")  # low-conf glitch ignored!
    push(1.8, 0.95, "Иисусе. Вся слава Отцу в\nсиле Святого Духа.")
    push(2.2, 0.90, "силе Святого Духа.\nвеликое ами")
    push(2.6, 0.95, "великое аминь», потому что")
    joined = " ".join(entries)
    assert joined.count("Иисусом") == 1, f"Duplicated rolling word: {entries}"
    assert "Йисуса" not in joined and "ТОГО" not in joined, f"Glitch leaked: {entries}"
    assert "аминь»" in joined and " ами " not in f" {joined} ", f"Half-word leaked: {entries}"

    # 1b. Fuzzy-prefix tail healing (`зоб` -> `заботится`, `псалог` -> `псалом-ответ.`)
    push(3.0, 0.92, "он знает, кто ты, он зоб")
    push(3.3, 0.98, "он знает, кто ты, он заботится о тебе.")
    assert "зоб" not in entries[-1] and "заботится" in entries[-1], f"Fuzzy prefix scar: {entries[-1]}"
    push(3.8, 0.90, "после первого чтения следует псалог")
    push(4.1, 0.97, "после первого чтения следует псалом-ответ.")
    assert "псалог" not in entries[-1] and "псалом-ответ." in entries[-1], f"Fuzzy prefix scar: {entries[-1]}"

    # 1c. Standalone numbers & decimals pass straight through cleanly
    push(4.5, 0.96, "между линиями 5 вольт и -3,3 вольт в 2024 году")
    assert "5" in entries[-1] and "-3,3" in entries[-1] and "2024" in entries[-1], f"Numbers dropped: {entries[-1]}"

    # 1d. Screen line breaks are preserved even when both lines are short!
    s.on_empty(4.8)
    s.on_empty(6.0)
    push(6.1, 0.98, "Привет, мир!\nКак дела?")
    assert entries[-1] == "Привет, мир!\nКак дела?", f"Line break lost: {entries[-1]!r}"

    # 1e. Never glue two distinct subtitles over a single shared word or mutate mid-sentence!
    s.on_empty(6.2)
    s.on_empty(7.4)
    push(7.5, 0.96, "Это возможно.")
    push(8.0, 0.97, "Возможно, мы подождем и посмотрим.")
    assert entries[-2] == "Это возможно." and entries[-1] == "Возможно, мы подождем и посмотрим.", (
        f"1-word overlap glued distinct lines: {entries[-2:]}"
    )
    push(8.5, 0.97, "Как, по-вашему, будет выглядеть искусственный общий интеллект к тому времени?")
    push(9.0, 0.98, "будет выглядеть?")
    assert "выглядеть? искусственный" not in entries[-2] and entries[-1] == "будет выглядеть?", (
        f"Mid-sentence false heal: {entries[-2:]}"
    )

    # 2. "Who's on First": repeated identical line AFTER caption clears (>=1.0s) is kept!
    s.on_empty(9.5)
    flushed = s.on_empty(10.7)
    counted.extend(flushed)
    before_n = len(entries)
    push(11.0, 0.96, "Кто на первой базе?")
    s.on_empty(11.5)
    s.on_empty(12.7)
    push(13.0, 0.96, "Кто на первой базе?")
    assert len(entries) == before_n + 2, f"Repeated line after pause dropped: {entries}"
    assert entries[-1] == "Кто на первой базе?" and entries[-2] == "Кто на первой базе?"

    # 3. Single-word subtitle after committed history must NEVER duplicate on confirm/refresh!
    push(13.5, 0.96, "Первый кадр с несколькими словами.")
    before_1w = len(entries)
    push(14.0, 0.58, "АВТОМОИВТРИТРОТЕТАНСАИТОМОБИЛЬ")
    push(14.15, 0.58, "АВТОМОИВТРИТРОТЕТАНСАИТОМОБИЛЬ")
    push(14.30, 0.58, "АВТОМОИВТРИТРОТЕТАНСАИТОМОБИЛЬ")
    assert len(entries) == before_1w + 1, f"Single-word subtitle duplicated: {entries[before_1w:]}"
    # Space-jitter merge/split healing (`Этону` <-> `Это Ну`) + per-word CTC confidence isolation
    s_sp = SubtitleStream()
    u_a = s_sp.feed("Привет Этону сегодня", 0.90, 0.66, now=1.0)
    assert len(u_a) == 1 and u_a[0].action == "new"
    u_b = s_sp.feed("Привет Это Ну сегодня", 0.94, 1.0, now=1.2)
    assert len(u_b) == 1 and u_b[0].action == "replace" and u_b[0].text == "Привет Это Ну сегодня"
    # Reverse jitter back to glued form must NOT duplicate or downgrade clean split words
    u_c = s_sp.feed("Привет Этону сегодня", 0.89, 0.66, now=1.4)
    assert not any(u.action in ("new", "replace") for u in u_c)

    s_pw = SubtitleStream()
    # Row 1 has high-conf clean words except 1 smudged letter in "Диха"; row 2 has a low-conf box
    r1 = "Сила Диха здесь"
    r1_confs = [0.98] * 4 + [0.97, 0.35, 0.98, 0.97] + [0.98] * 5
    r2 = "сейчас"
    r2_confs = [0.56] * 6
    s_pw.feed(f"{r1}\n{r2}", 0.56, 0.75, now=2.0, row_char_confs=[r1_confs, r2_confs])
    assert s_pw._para[0].conf > 0.95 and s_pw._para[1].conf < 0.70 and s_pw._para[3].conf < 0.60
    u_heal = s_pw.feed(
        "Сила Духа здесь\nсейчас",
        0.56,
        1.0,
        now=2.2,
        row_char_confs=[[0.98] * 13, [0.56] * 6],
    )
    assert any(u.action == "replace" and "Сила Духа здесь" in u.text for u in u_heal)

    print("  [OK] rolling subtitle stream (zero duplicates, self-healing draft, Who's on First)")


def test_chinese_mode():
    from core.worker import PipelineWorker
    from core.zh.dictionary import ChineseDictionary
    from core.zh.glossary import shared_zh_glossary
    from core.zh.rules import (
        clean_zh_line,
        has_cjk,
        is_zh_player_ui,
        known_zh_word_ratio,
        looks_like_zh_subtitle,
    )

    g = shared_zh_glossary()
    g.ensure()

    # Surname junk filtered out in favor of real everyday meanings
    zhang = g.lookup("张")
    assert zhang is not None and "surname" not in zhang.short_gloss.lower(), f"Bad gloss: {zhang}"
    wang = g.lookup("王")
    assert wang is not None and "king" in wang.short_gloss.lower(), f"Bad gloss: {wang}"
    nihao = g.lookup("你好")
    assert nihao is not None and nihao.pinyin == "nǐ hǎo" and "hello" in nihao.short_gloss.lower()

    # Traditional maps cleanly to Simplified & Viterbi DP resolves overlapping ambiguities
    assert g.normalize("說話") == "说话"
    assert g.segment_cjk_run("你好世界") == ["你好", "世界"]
    assert g.segment_cjk_run("你好朋友") == ["你", "好朋友"]
    assert g.segment_cjk_run("对不起我不知道") == ["对不起", "我", "不", "知道"]
    assert g.segment_cjk_run("提供产品和服务") == ["提供", "产品", "和", "服务"]
    assert g.segment_cjk_run("研究生命科学") == ["研究", "生命科学"]
    assert g.segment_cjk_run("结婚的和尚未结婚的") == ["结婚", "的", "和", "尚未", "结婚", "的"]
    assert has_cjk("你好") and not has_cjk("Привет")
    assert clean_zh_line("  你好   世界  ") == "你好 世界"
    assert known_zh_word_ratio("你好朋友", g) == 1.0
    assert looks_like_zh_subtitle("你好朋友", g)
    assert is_zh_player_ui("Show moreMore Posy 1.1K 1h ago")
    assert is_zh_player_ui("抖音寶藏51 1d ago")
    assert not is_zh_player_ui("你好，世界！")

    # Distant browser sidebar boxes are excluded by _group_rows
    sub_box = OcrBox(300, 100, 460, 136, "你好朋友", 0.96)
    sidebar_en = OcrBox(1150, 102, 1450, 132, "Show more 1.1K 1h ago", 0.92)
    rows_g, _ = PipelineWorker._group_rows([sub_box, sidebar_en], target_fn=has_cjk)
    assert len(rows_g) == 1 and len(rows_g[0]) == 1 and rows_g[0][0].text == "你好朋友"

    # Siloed ChineseDictionary with stacked Pinyin + English interlinear glosses
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "dictionary_zh.sqlite")
        d = ChineseDictionary(db_path=db_path, glossary=g)
        changed = d.add_from("你好，朋友！说话。")
        assert "你好" in changed and "朋友" in changed and "说话" in changed
        rows = d.tokenize_for_transcript("你好，朋友！")
        zh_toks = [t for t in rows[0] if t.is_russian]
        assert [t.surface for t in zh_toks] == ["你好", "朋友"]
        assert zh_toks[0].accented == "nǐ hǎo" and "hello" in zh_toks[0].short_gloss.lower()
        fam_nh = d.family("你好")
        assert fam_nh is not None and "nǐ hǎo" in fam_nh.short_gloss and "hello" in fam_nh.short_gloss.lower()
        assert d.toggle("你好") is True
        assert d.is_known("你好") is True
        assert d.is_known("朋友") is False
        d.close()

    # Chinese SubtitleStream deduplication (no spaces inserted between CJK words)
    s = SubtitleStream(g, lang="zh")
    u1 = s.feed("你好朋友", 0.95, 1.0, now=1.0)
    assert len(u1) == 1 and u1[0].action == "new" and u1[0].text == "你好朋友"
    u2 = s.feed("你好朋友", 0.95, 1.0, now=1.2)
    assert not any(u.action in ("new", "replace") for u in u2)
    print("  [OK] Mandarin Chinese mode (cleaned CC-CEDICT, pinyin glosses, siloed dict & stream)")


if __name__ == "__main__":
    print("Running Subtitle Reader verification suite...")
    test_glossary()
    test_deterministic_rules()
    test_subtitle_stream()
    test_chinese_mode()
    test_hotspot_and_manual_controls()
    test_change_gate_and_static()
    test_dictionary_and_quarantine()
    test_ui_headless()
    print("ALL TESTS PASSED.")
