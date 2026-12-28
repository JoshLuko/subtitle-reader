"""Main Russian Subtitle Reader v3 companion window.

Nothing is painted on the video screen during normal watching. Everything lives
here: live transcript with toggleable Interlinear Definitions, targeting controls
(X/Y/W/H + 15px D-pad + Auto Hotspot), and the Personal Dictionary.
"""

from __future__ import annotations

import json
import os

from PyQt5.QtCore import QPoint, QRect, QSize, Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QShortcut,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.capture import Rect
from core.dictionary import PersonalDictionary
from core.region import write_settings
from core.worker import AreaSnapshot, DiagEvent, PipelineWorker, TranscriptEvent
from core.zh.dictionary import ChineseDictionary
from .area_tint import AreaTintOverlay
from .controls import TargetingControls
from .diagnostics import DiagnosticsStrip
from .dict_panel import DictionaryPanel
from .transcript import InterlinearTranscript


STYLE = """
QWidget { background:#101318; color:#e6ebf2; font-family:"Segoe UI", "DejaVu Sans", "Microsoft YaHei", "Droid Sans Fallback", sans-serif; }
QPushButton {
    background:#1b222c; border:1px solid #2b3543; border-radius:6px;
    padding:5px 11px; font-size:13px; color:#dde5f0;
}
QPushButton:hover { background:#232c38; border-color:#3a485a; }
QPushButton:checked { background:#264636; border-color:#428a64; color:#eef7f1; }
QSplitter::handle { background:#1f2732; width:4px; }
"""


class MainWindow(QWidget):
    def __init__(
        self,
        worker: PipelineWorker,
        dictionary: PersonalDictionary,
        tint: AreaTintOverlay,
        initial_rect: Rect,
        settings_path: str | None = None,
    ):
        super().__init__()
        self.worker = worker
        self.dictionary = dictionary
        self.tint = tint
        self._settings_path = settings_path
        self.lang = getattr(worker, "lang", "ru")
        self._epoch = 0
        self._dict_factories = {
            "ru": PersonalDictionary,
            "zh": ChineseDictionary,
        }

        self.setWindowTitle("Subtitle Reader — Mandarin" if self.lang == "zh" else "Subtitle Reader — Russian")
        self.resize(1040, 820)
        self.setStyleSheet(STYLE)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 8)
        root.setSpacing(8)

        # -- Primary toolbar -------------------------------------------------
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.btn_area = QPushButton("Show area")
        self.btn_area.setCheckable(True)
        self.btn_area.setToolTip("Show targeting box overlay and X/Y/W/H + 15px D-pad controls")
        self.btn_area.toggled.connect(self._on_show_area)
        bar.addWidget(self.btn_area)

        self.btn_soft_reset = QPushButton("Soft Reset")
        self.btn_soft_reset.setToolTip("Reset OCR to its just-launched state (transcript, log and ticker are kept)")
        self.btn_soft_reset.clicked.connect(lambda: self.worker.soft_reset())
        bar.addWidget(self.btn_soft_reset)

        self.btn_interlinear = QPushButton("Interlinear Definitions")
        self.btn_interlinear.setCheckable(True)
        self.btn_interlinear.setToolTip("Show short English definitions underneath unknown Russian words")
        self.btn_interlinear.toggled.connect(self._on_interlinear)
        bar.addWidget(self.btn_interlinear)

        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setCheckable(True)
        self.btn_pause.toggled.connect(self._on_pause)
        bar.addWidget(self.btn_pause)

        self.btn_copy = QPushButton("Copy")
        self.btn_copy.setToolTip("Copy full transcript (Ctrl+C); right-click any line to copy just that line")
        self.btn_copy.clicked.connect(self._on_copy)
        bar.addWidget(self.btn_copy)

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setToolTip("Clear transcript for a new video (Personal Dictionary is kept)")
        self.btn_clear.clicked.connect(self._on_clear)
        bar.addWidget(self.btn_clear)

        self.btn_lang = QPushButton()
        self.btn_lang.setCheckable(True)
        self.btn_lang.setChecked(self.lang == "zh")
        self._sync_lang_ui()
        self.btn_lang.toggled.connect(self._on_switch_language)
        bar.addWidget(self.btn_lang)

        bar.addStretch(1)

        self.btn_known = QPushButton("Knowns")
        self.btn_unknown = QPushButton("Unknowns")
        self.btn_defined = QPushButton("Defined Only")
        self.btn_defined.setToolTip("Hide entries without an English definition (proper nouns, slang, or legacy OCR typos)")
        for b in (self.btn_known, self.btn_unknown, self.btn_defined):
            b.setCheckable(True)
            b.setChecked(True)
            b.toggled.connect(self._on_filter)
            bar.addWidget(b)

        self.btn_sort_alpha = QPushButton("Alphabetical")
        self.btn_sort_freq = QPushButton("Frequency")
        self.btn_sort_alpha.setToolTip("Sort the dictionary A–Я")
        self.btn_sort_freq.setToolTip("Sort the dictionary by times seen, most first")
        self._sort_group = QButtonGroup(self)
        self._sort_group.setExclusive(True)
        for b in (self.btn_sort_alpha, self.btn_sort_freq):
            b.setCheckable(True)
            self._sort_group.addButton(b)
            bar.addWidget(b)
        self.btn_sort_alpha.setChecked(True)
        self.btn_sort_alpha.toggled.connect(self._on_sort)

        self.btn_dict = QPushButton("Personal Dictionary")
        self.btn_dict.setCheckable(True)
        self.btn_dict.setChecked(True)
        self.btn_dict.toggled.connect(self._on_show_dict)
        bar.addWidget(self.btn_dict)

        self.btn_stats = QPushButton("Stats")
        self.btn_stats.setCheckable(True)
        self.btn_stats.setChecked(False)
        self.btn_stats.setToolTip("Show vocabulary and sighting coverage statistics")
        self.btn_stats.toggled.connect(self._on_show_stats)
        bar.addWidget(self.btn_stats)

        root.addLayout(bar)

        # -- Precision targeting controls (X, Y, W, H + 15px D-pad) ----------
        self.controls = TargetingControls(initial_rect, self)
        self.controls.setVisible(False)
        self.controls.rect_submitted.connect(self._on_manual_rect)
        self.controls.nudged.connect(self._on_nudge)
        root.addWidget(self.controls)

        # -- Body: Interlinear Transcript + Personal Dictionary --------------
        self.splitter = QSplitter(Qt.Horizontal)
        self.transcript = InterlinearTranscript(lang=self.lang)
        self.transcript.word_clicked.connect(self._on_transcript_word_clicked)
        self.transcript.line_copied.connect(
            lambda _txt: self.lbl_status.setText("Copied subtitle line to clipboard")
        )
        self.splitter.addWidget(self.transcript)

        self.dict_panel = DictionaryPanel(dictionary)
        self.dict_panel.known_toggled.connect(self._on_dict_known_toggled)

        self.stats_panel = self._build_stats_panel()
        self.stats_panel.setVisible(False)

        self._right_col = QWidget()
        right_layout = QVBoxLayout(self._right_col)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        right_layout.addWidget(self.dict_panel, 1)
        right_layout.addWidget(self.stats_panel, 0)

        self.splitter.addWidget(self._right_col)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([680, 340])
        root.addWidget(self.splitter, 1)

        # -- Footer status strip + collapsible diagnostics ticker ------------
        foot = QHBoxLayout()
        foot.setSpacing(6)
        self.btn_diag = QPushButton("▸")
        self.btn_diag.setCheckable(True)
        self.btn_diag.setFixedSize(22, 20)
        self.btn_diag.setStyleSheet(
            "QPushButton { background:#161b23; border:1px solid #283240; border-radius:4px;"
            " padding:0; font-size:11px; color:#9aa6b8; }"
            "QPushButton:hover { background:#202834; color:#eef3fa; }"
            "QPushButton:checked { background:#1e352b; border-color:#3d7c5b; color:#dff5e8; }"
        )
        self.btn_diag.setToolTip("Toggle live OCR ticker tape & CPU diagnostics")
        self.btn_diag.toggled.connect(self._on_toggle_diag)
        foot.addWidget(self.btn_diag)

        self.lbl_status = QLabel("Starting…")
        self.lbl_status.setStyleSheet("color:#7b8798; font-size:12px;")
        foot.addWidget(self.lbl_status, 1)
        root.addLayout(foot)

        self.diag_strip = DiagnosticsStrip(self)
        self.diag_strip.setVisible(False)
        root.addWidget(self.diag_strip)

        # -- Signals & shortcuts ---------------------------------------------
        self._bind_worker(worker)

        QShortcut(QKeySequence("Ctrl+Shift+C"), self, self._on_copy)
        QShortcut(QKeySequence("Ctrl+C"), self, self._on_copy)

        self._load_ui_prefs()
        self._update_counts()

    # -- toolbar handlers ----------------------------------------------------
    def _on_toggle_diag(self, on: bool) -> None:
        self.btn_diag.setText("▾" if on else "▸")
        self.diag_strip.setVisible(on)
        self._save_ui_pref("show_diag", on)

    def _on_diag_event(self, ev: DiagEvent, epoch: int | None = None) -> None:
        if epoch is not None and epoch != self._epoch:
            return
        self.diag_strip.append_event(ev)

    def _on_show_area(self, on: bool) -> None:
        self.controls.setVisible(on)
        self.tint.setVisible(on)
        self._save_ui_pref("show_area", on)

    def _on_interlinear(self, on: bool) -> None:
        self.transcript.set_interlinear(on)
        self._save_ui_pref("interlinear", on)

    def _on_pause(self, paused: bool) -> None:
        self.worker.set_paused(paused)
        self.btn_pause.setText("Resume" if paused else "Pause")
        if paused:
            self.lbl_status.setText("Paused")

    def _on_copy(self) -> None:
        self.transcript.copy_all()
        self.lbl_status.setText("Transcript copied to clipboard")

    def _on_clear(self) -> None:
        self.transcript.clear()
        self.worker.clear_stream()
        self.lbl_status.setText("Transcript cleared")

    def _sync_lang_ui(self) -> None:
        is_zh = self.lang == "zh"
        self.btn_lang.setText("ZH · 中文" if is_zh else "RU · Русский")
        self.btn_lang.setToolTip(
            "Active: Mandarin Chinese — click to switch to Russian"
            if is_zh
            else "Active: Russian — click to switch to Mandarin Chinese"
        )
        self.btn_interlinear.setToolTip(
            "Show Pinyin + English definitions underneath unknown Chinese words"
            if is_zh
            else "Show short English definitions underneath unknown Russian words"
        )
        self.setWindowTitle("Subtitle Reader — Mandarin" if is_zh else "Subtitle Reader — Russian")

    def _bind_worker(self, worker: PipelineWorker) -> None:
        self._epoch += 1
        ep = self._epoch
        worker.transcript_ready.connect(
            lambda ev, e=ep: self._on_transcript_event(ev, e), Qt.QueuedConnection
        )
        worker.dict_changed.connect(
            lambda lemmas, e=ep: self._on_dict_changed(lemmas, e), Qt.QueuedConnection
        )
        worker.area_changed.connect(
            lambda snap, e=ep: self._on_area_changed(snap, e), Qt.QueuedConnection
        )
        worker.status_changed.connect(
            lambda msg, e=ep: (self.lbl_status.setText(msg) if e == self._epoch else None),
            Qt.QueuedConnection,
        )
        worker.diag_ready.connect(
            lambda ev, e=ep: self._on_diag_event(ev, e), Qt.QueuedConnection
        )

    def _on_switch_language(self, to_zh: bool, worker_factory=None) -> None:
        new_lang = "zh" if to_zh else "ru"
        if new_lang == self.lang:
            return
        # Immediately invalidate all in-flight queued signals from the previous language!
        self._epoch += 1
        self.btn_lang.setEnabled(False)
        self.lbl_status.setText(
            "Switching to Mandarin Chinese…" if new_lang == "zh" else "Switching to Russian…"
        )
        old_worker = self.worker
        old_dict = self.dictionary
        region_mgr = old_worker.region_mgr
        was_running = old_worker.isRunning()
        for sig in (
            old_worker.transcript_ready,
            old_worker.dict_changed,
            old_worker.area_changed,
            old_worker.status_changed,
            old_worker.diag_ready,
        ):
            try:
                sig.disconnect()
            except Exception:  # noqa: BLE001
                pass
        old_worker.stop()
        old_worker.wait()
        old_dict.close()

        # Keep targeting box, Show area, Interlinear, Pause, & filter toggles 100% unchanged;
        # only swap OCR/glossary/DB.
        self.lang = new_lang
        self._sync_lang_ui()
        self.transcript.set_language(new_lang)

        self.dictionary = self._dict_factories[new_lang]()
        self.dict_panel.set_dictionary(self.dictionary)
        self._update_counts()

        self.worker = (
            worker_factory(region_mgr, self.dictionary, new_lang)
            if worker_factory is not None
            else PipelineWorker(region_mgr, self.dictionary, lang=new_lang)
        )
        self.worker.set_paused(self.btn_pause.isChecked())
        self._bind_worker(self.worker)
        self._save_ui_pref("language", new_lang)
        if was_running:
            self.worker.start()
        elif self.btn_pause.isChecked():
            self.lbl_status.setText("Paused")
        else:
            self.lbl_status.setText("Ready")
        self.btn_lang.setEnabled(True)

    def _on_show_dict(self, on: bool) -> None:
        self.dict_panel.setVisible(on)
        self._right_col.setVisible(on or self.btn_stats.isChecked())
        self.btn_known.setVisible(on)
        self.btn_unknown.setVisible(on)
        self.btn_defined.setVisible(on)
        self.btn_sort_alpha.setVisible(on)
        self.btn_sort_freq.setVisible(on)
        self._save_ui_pref("show_dict", on)

    def _on_show_stats(self, on: bool) -> None:
        self.stats_panel.setVisible(on)
        self._right_col.setVisible(on or self.btn_dict.isChecked())
        self._save_ui_pref("show_stats", on)

    def _on_sort(self, _on: bool = False) -> None:
        mode = "freq" if self.btn_sort_freq.isChecked() else "alpha"
        self.dict_panel.set_sort(mode)
        self._save_ui_pref("dict_sort", mode)

    def _on_filter(self, _on: bool = False) -> None:
        show_k = self.btn_known.isChecked()
        show_u = self.btn_unknown.isChecked()
        defined_only = self.btn_defined.isChecked()
        self.dict_panel.set_filter(show_k, show_u, defined_only)
        self._save_ui_pref("show_known", show_k)
        self._save_ui_pref("show_unknown", show_u)
        self._save_ui_pref("defined_only", defined_only)
        self._update_counts()

    # -- targeting handlers --------------------------------------------------
    def _on_manual_rect(self, rect: Rect) -> None:
        applied = self.worker.set_manual_rect(rect)
        self.controls.set_rect(applied)
        self.tint.set_rect_preview(applied)

    def _on_nudge(self, dx: int, dy: int) -> None:
        applied = self.worker.nudge_rect(dx, dy)
        self.controls.set_rect(applied)
        self.tint.set_rect_preview(applied)

    def _on_area_changed(self, snap: AreaSnapshot, epoch: int | None = None) -> None:
        if epoch is not None and epoch != self._epoch:
            return
        self.controls.set_rect(snap.active)
        self.tint.update_snapshot(snap)

    # -- transcript & dictionary sync ----------------------------------------
    def _on_transcript_event(self, ev: TranscriptEvent, epoch: int | None = None) -> None:
        if epoch is not None and epoch != self._epoch:
            return
        self.transcript.apply_event(ev.action, ev.text, ev.token_rows)
        if ev.changed_lemmas:
            self.dict_panel.refresh_lemmas(ev.changed_lemmas)
            self._update_counts()

    def _on_dict_changed(self, lemmas: list[str], epoch: int | None = None) -> None:
        if epoch is not None and epoch != self._epoch:
            return
        if lemmas:
            self.dict_panel.refresh_lemmas(lemmas)
            self._update_counts()

    def _on_transcript_word_clicked(self, lemma: str) -> None:
        new_known = self.dictionary.toggle(lemma)
        self.transcript.update_known(lemma, new_known)
        self.dict_panel.refresh_lemmas([lemma])
        self._update_counts()

    def _on_dict_known_toggled(self, lemma: str, new_known: bool) -> None:
        self.transcript.update_known(lemma, new_known)
        self._update_counts()

    def _build_stats_panel(self) -> QWidget:
        panel = QWidget(self)
        panel.setObjectName("StatsPanel")
        panel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
        panel.setStyleSheet(
            "#StatsPanel { background:#0d1015; border:1px solid #222b36; border-radius:6px; }"
            "#StatsPanel QLabel { background:#141a22; border:1px solid #242e3b; border-radius:4px;"
            " padding:3px 8px; font-size:11px; color:#9aa6b8; }"
        )
        flow = _FlowLayout(panel, margin=8, spacing=6)

        self._lbl_stat_total = QLabel("0 Total Words")
        self._lbl_stat_total.setStyleSheet(
            "color:#e6edf5; font-weight:600; background:#141a22; border:1px solid #2a3646;"
        )

        self._lbl_stat_split = QLabel("0 Known (0%) / 0 Unknown (0%)")
        self._lbl_stat_split.setTextFormat(Qt.RichText)

        self._lbl_stat_coverage = QLabel("Coverage of Total Sightings: 0% · Session: 0%")
        self._lbl_stat_coverage.setStyleSheet(
            "color:#62d0ff; font-weight:600; background:#101c26; border:1px solid #1f3b4d;"
        )

        self._lbl_stat_core = QLabel("Top 95% Sightings (≥1): 0.0%")
        self._lbl_stat_core.setStyleSheet(
            "color:#b794f4; font-weight:600; background:#191426; border:1px solid #35294d;"
        )

        for lbl in (
            self._lbl_stat_total,
            self._lbl_stat_split,
            self._lbl_stat_coverage,
            self._lbl_stat_core,
        ):
            flow.addWidget(lbl)
        return panel

    def _update_counts(self) -> None:
        total, known, unknown, coverage = self.dictionary.stats()
        known_pct = (known / total * 100.0) if total > 0 else 0.0
        unknown_pct = (unknown / total * 100.0) if total > 0 else 0.0
        sess_cov = self.transcript.session_coverage()
        min_k, core_cov = self.dictionary.core_coverage()

        self._lbl_stat_total.setText(f"{total:,} Total Words")
        self._lbl_stat_split.setText(
            f"<span style='color:#4fd08a;font-weight:600;'>{known:,} Known ({known_pct:.0f}%)</span>"
            f" <span style='color:#5c6878;'>/</span> "
            f"<span style='color:#f2c46d;font-weight:600;'>{unknown:,} Unknown ({unknown_pct:.0f}%)</span>"
        )
        self._lbl_stat_coverage.setText(
            f"Coverage of Total Sightings: {coverage:.0f}% · Session: {sess_cov:.0f}%"
        )
        self._lbl_stat_core.setText(f"Top 95% Sightings (≥{min_k}): {core_cov:.1f}%")
        self._lbl_stat_core.setToolTip(
            f"Coverage among words seen ≥{min_k} times, after dropping the bottom 5% of "
            "total sightings (rare/one-off words and OCR noise). The threshold updates "
            "automatically as your dictionary grows."
        )

    # -- preferences ---------------------------------------------------------
    def _load_ui_prefs(self) -> None:
        show_k = True
        show_u = True
        defined_only = True
        show_dict = True
        show_stats = False
        show_area = False
        show_diag = False
        interlinear = False
        dict_sort = "alpha"
        if self._settings_path and os.path.isfile(self._settings_path):
            try:
                with open(self._settings_path, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data.get("interlinear"), bool):
                    interlinear = data["interlinear"]
                if isinstance(data.get("defined_only"), bool):
                    defined_only = data["defined_only"]
                if isinstance(data.get("show_known"), bool):
                    show_k = data["show_known"]
                if isinstance(data.get("show_unknown"), bool):
                    show_u = data["show_unknown"]
                if isinstance(data.get("show_dict"), bool):
                    show_dict = data["show_dict"]
                if isinstance(data.get("show_stats"), bool):
                    show_stats = data["show_stats"]
                if isinstance(data.get("show_area"), bool):
                    show_area = data["show_area"]
                if isinstance(data.get("show_diag"), bool):
                    show_diag = data["show_diag"]
                if data.get("dict_sort") in ("alpha", "freq"):
                    dict_sort = data["dict_sort"]
            except Exception:  # noqa: BLE001
                pass

        for btn, val in (
            (self.btn_known, show_k),
            (self.btn_unknown, show_u),
            (self.btn_defined, defined_only),
            (self.btn_dict, show_dict),
            (self.btn_stats, show_stats),
            (self.btn_area, show_area),
            (self.btn_interlinear, interlinear),
            (self.btn_diag, show_diag),
            (self.btn_sort_alpha, dict_sort == "alpha"),
            (self.btn_sort_freq, dict_sort == "freq"),
        ):
            btn.blockSignals(True)
            btn.setChecked(val)
            btn.blockSignals(False)

        self.btn_diag.setText("▾" if show_diag else "▸")
        self.diag_strip.setVisible(show_diag)

        self.transcript.set_interlinear(interlinear)
        self.controls.setVisible(show_area)
        self.tint.setVisible(show_area)
        self.dict_panel.setVisible(show_dict)
        self.stats_panel.setVisible(show_stats)
        self._right_col.setVisible(show_dict or show_stats)
        self.btn_known.setVisible(show_dict)
        self.btn_unknown.setVisible(show_dict)
        self.btn_defined.setVisible(show_dict)
        self.btn_sort_alpha.setVisible(show_dict)
        self.btn_sort_freq.setVisible(show_dict)
        self.dict_panel.set_sort(dict_sort)
        self.dict_panel.set_filter(show_k, show_u, defined_only)

    def _save_ui_pref(self, key: str, value) -> None:
        if not self._settings_path:
            return
        try:
            os.makedirs(os.path.dirname(self._settings_path), exist_ok=True)
            data = {}
            if os.path.isfile(self._settings_path):
                with open(self._settings_path, encoding="utf-8") as f:
                    data = json.load(f)
            data[key] = value
            write_settings(self._settings_path, data)
        except Exception:  # noqa: BLE001
            pass

    def closeEvent(self, event) -> None:
        self._epoch += 1
        self.tint.close()
        self.worker.stop()
        self.worker.wait()
        self.dictionary.close()
        super().closeEvent(event)


class _FlowLayout(QLayout):
    """Wrapping horizontal layout that never forces parent minimum width."""

    def __init__(self, parent: QWidget | None = None, margin: int = 8, spacing: int = 6) -> None:
        super().__init__(parent)
        self.setContentsMargins(margin, 6, margin, 6)
        self._spacing = spacing
        self._items: list = []

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientations(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        m = self.contentsMargins()
        return QSize(m.left() + m.right(), m.top() + m.bottom() + 26)

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        m = self.contentsMargins()
        eff = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x = eff.x()
        y = eff.y()
        line_h = 0
        for item in self._items:
            sz = item.sizeHint()
            next_x = x + sz.width() + self._spacing
            if next_x - self._spacing > eff.right() and line_h > 0:
                x = eff.x()
                y += line_h + self._spacing
                next_x = x + sz.width() + self._spacing
                line_h = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), sz))
            x = next_x
            line_h = max(line_h, sz.height())
        return (y + line_h - rect.y()) + m.bottom()
