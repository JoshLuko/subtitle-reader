"""End-to-end verification tests for Russian Subtitles v3."""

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
from core.gate import ChangeGate, guard_has_new_text  # noqa: E402
from core.glossary import shared_glossary  # noqa: E402
from core.region import RegionManager  # noqa: E402
from core.rules import (  # noqa: E402
    classify_transition,
    clean_line,
    is_player_ui,
    known_word_ratio,
    stitch_wrapped_hyphens,
)
from core.static import OcrBox, StaticFilter  # noqa: E402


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
    # Out-of-vocab English proper noun stays English (zero collateral damage)
    assert "Substack" in clean_line("Я читаю Substack")
    # Real standup regressions: all-twin Russian word, math symbol, glued lead/trail, case/punct
    assert clean_line("небольшое её nricytctbie.") == "небольшое её присутствие."
    assert clean_line(">> \u2203то") == ">> Это"
    assert clean_line("Язакину всюжизнь такэто возрастдля") == "Я закину всю жизнь так это возраст для"
    assert clean_line("ТаМ , ,эТо *знь тусовки. S") == "Там, это знь тусовки."
    # Glued preposition splitting
    assert clean_line("вдоме незнаю") == "в доме не знаю"
    # Split-word fusing
    assert clean_line("пр ивет") == "привет"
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


def test_dedup_and_scroll():
    # Exact / twin duplicate
    act, _, _ = classify_transition("Привет мир", "Пpивет миp", 0.3, 0.95)
    assert act == "same"
    # Growing rolling caption -> replace
    act, out, base = classify_transition("Я хочу сказать", "Я хочу сказать тебе правду", 0.4, 0.95)
    assert act == "replace" and out == "Я хочу сказать тебе правду" and base == "Я хочу сказать"
    # 2-line rolling caption scrolling up -> only novel bottom line emitted!
    act, out, _ = classify_transition(
        "Первая строка текста\nВторая строка текста",
        "Вторая строка текста\nТретья новая строка",
        0.8,
        0.95,
    )
    assert act == "scroll" and out == "Третья новая строка", f"Got: {(act, out)}"

    # Standup dedup regressions: short subset, multi-word subset, fade-out ghost, superset recovery
    assert classify_transition("Там ВЫ", "ВЫ", 0.4, 0.91, prev_conf=0.65)[0] == "same"
    assert (
        classify_transition("они и вообще мы жили в\nменя", "они вообще\nменя", 1.0, 0.99, prev_conf=0.88)[0]
        == "same"
    )
    assert (
        classify_transition(
            "Ты должен всё время чувствовать\nнебольшое её присутствие.",
            "Ты должен время чувствовать\nнебольшое её присутствие.",
            1.2,
            0.65,
            prev_conf=0.96,
            prev_ratio=1.0,
            new_ratio=0.86,
        )[0]
        == "same"
    )
    act, out, _ = classify_transition(
        "меня Мама\nне знаю, где проходили такие тусовки.",
        "меня мама банкир, отец шахтёр. И я даже\nне знаю, где проходили такие тусовки.",
        1.6,
        0.75,
        prev_conf=0.86,
    )
    assert act == "replace" and "шахтёр" in out, f"Got: {(act, out)}"
    print("  [OK] dedup, fade-out ghost guard, superset recovery & scroll overlap")


def test_hotspot_and_manual_controls():
    mon = Rect(0, 0, 1920, 1080)
    with tempfile.TemporaryDirectory() as td:
        mgr = RegionManager(mon, settings_path=os.path.join(td, "settings.json"))
        p0 = mgr.plan(1.0)
        assert not p0.locked and not p0.manual

        # Feed 3 confirmed Cyrillic hits -> locks tight hotspot + upper guard
        env = p0.envelope
        for i in range(3):
            mgr.observe(env, [(400.0, env.h - 90.0, 1300.0, env.h - 52.0)], now=2.0 + i)

        p1 = mgr.plan(6.0)
        assert p1.locked and not p1.manual
        assert p1.active.h < env.h
        assert p1.upper_guard is not None
        assert p1.upper_guard.y + p1.upper_guard.h == p1.active.y

        # 3-line burst crowding top edge expands upward
        assert mgr.crowds_top([(100.0, 4.0, 500.0, 40.0)])
        up = mgr.expanded_up(p1.active)
        assert up.y < p1.active.y and up.h > p1.active.h

        # Manual 15px D-pad nudge & persistence
        r_before = mgr.current_rect
        r_nudged = mgr.nudge(15, -15)
        assert mgr.manual
        assert r_nudged.x == r_before.x + 15 and r_nudged.y == r_before.y - 15
        assert r_nudged.w == r_before.w and r_nudged.h == r_before.h

        # Re-open from settings.json restores manual rect
        mgr2 = RegionManager(mon, settings_path=os.path.join(td, "settings.json"))
        assert mgr2.manual and mgr2.current_rect == r_nudged

        # Auto reset
        mgr2.set_auto()
        assert not mgr2.manual and not mgr2.plan(10.0).locked
    print("  [OK] adaptive hotspot + guard strip + 15px D-pad")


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

    # Upper guard strip burst detection
    g_empty = np.zeros((60, 800, 4), dtype=np.uint8)
    trig0, mask0 = guard_has_new_text(g_empty, None)
    assert not trig0
    g_text = np.zeros((60, 800, 4), dtype=np.uint8)
    for x in range(120, 500, 22):
        g_text[12:48, x : x + 10, :3] = 255
    trig1, _ = guard_has_new_text(g_text, mask0)
    assert trig1

    # Static logo suppressor (>8s locks, differing text at score>=0.65 unlocks; real Russian sentences never lock)
    sf = StaticFilter()
    logo = OcrBox(10, 10, 120, 40, "CHANNEL1", 0.92)
    kept, locks = sf.filter([logo], 0, 0, now=0.0)
    assert len(kept) == 1 and not locks
    kept, locks = sf.filter([logo], 0, 0, now=8.5)
    assert len(kept) == 0 and len(locks) == 1
    sub = OcrBox(12, 12, 118, 38, "Настоящий текст", 0.70)
    kept, locks = sf.filter([sub], 0, 0, now=9.0)
    assert len(kept) == 1 and len(locks) == 0
    # Paused multi-word Russian sentence stays >10s without ever locking!
    paused = OcrBox(100, 20, 600, 60, "Это настоящий русский текст на экране", 0.95)
    sf.filter([paused], 0, 0, now=10.0)
    kept, locks = sf.filter([paused], 0, 0, now=22.0)
    assert len(kept) == 1 and len(locks) == 0
    print(f"  [OK] change gate ({gate_ms:.2f}ms/frame) & static filter")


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

        # Aspect / prefix family linking
        d.add_from("сделать")
        fam_sd = d.family("сделать")
        assert fam_sd is not None and fam_sd.prefix_base == "делать"

        # Toggle Known & verify interlinear tokens
        assert d.toggle("дом") is True
        toks = d.tokenize_for_transcript("Мой дом красивый")
        by_lem = {t.lemma: t for t in toks[0] if t.is_russian}
        assert by_lem["дом"].known is True
        assert by_lem["красивый"].known is False and bool(by_lem["красивый"].short_gloss)
        d.close()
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
            assert d.is_known("привет") is True
        finally:
            win.close()
            d.close()
            app.processEvents()
    print("  [OK] headless Qt UI (interlinear, dictionary panel, X/Y/W/H + 15px D-pad)")


if __name__ == "__main__":
    print("Running Russian Subtitles v3 verification suite...")
    test_glossary()
    test_deterministic_rules()
    test_dedup_and_scroll()
    test_hotspot_and_manual_controls()
    test_change_gate_and_static()
    test_dictionary_and_quarantine()
    test_ui_headless()
    print("ALL TESTS PASSED.")
