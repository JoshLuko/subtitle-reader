"""Main Russian Subtitle Reader v3 companion window.

Nothing is painted on the video screen during normal watching. Everything lives
here: live transcript with toggleable Interlinear Definitions, targeting controls
(X/Y/W/H + 15px D-pad + Auto Hotspot), and the Personal Dictionary.
"""

from __future__ import annotations

import json
import os

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QShortcut,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.capture import Rect
from core.dictionary import PersonalDictionary
from core.worker import AreaSnapshot, PipelineWorker, TranscriptEvent
from .area_tint import AreaTintOverlay
from .controls import TargetingControls
from .dict_panel import DictionaryPanel
from .transcript import InterlinearTranscript


STYLE = """
QWidget { background:#101318; color:#e6ebf2; font-family:"Segoe UI", "DejaVu Sans", sans-serif; }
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

        self.setWindowTitle("Russian Subtitles v3")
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
        self.btn_area.setToolTip("Show targeting zone preview and X/Y/W/H + 15px D-pad controls")
        self.btn_area.toggled.connect(self._on_show_area)
        bar.addWidget(self.btn_area)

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

        self.btn_dict = QPushButton("Personal Dictionary")
        self.btn_dict.setCheckable(True)
        self.btn_dict.setChecked(True)
        self.btn_dict.toggled.connect(self._on_show_dict)
        bar.addWidget(self.btn_dict)

        root.addLayout(bar)

        # -- Precision targeting controls (X, Y, W, H + 15px D-pad + Auto) ---
        self.controls = TargetingControls(initial_rect, self)
        self.controls.setVisible(False)
        self.controls.rect_submitted.connect(self._on_manual_rect)
        self.controls.nudged.connect(self._on_nudge)
        self.controls.auto_requested.connect(self._on_auto_hotspot)
        root.addWidget(self.controls)

        # -- Body: Interlinear Transcript + Personal Dictionary --------------
        self.splitter = QSplitter(Qt.Horizontal)
        self.transcript = InterlinearTranscript()
        self.transcript.word_clicked.connect(self._on_transcript_word_clicked)
        self.transcript.line_copied.connect(
            lambda _txt: self.lbl_status.setText("Copied subtitle line to clipboard")
        )
        self.splitter.addWidget(self.transcript)

        self.dict_panel = DictionaryPanel(dictionary)
        self.dict_panel.known_toggled.connect(self._on_dict_known_toggled)
        self.splitter.addWidget(self.dict_panel)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([680, 340])
        root.addWidget(self.splitter, 1)

        # -- Footer status strip ---------------------------------------------
        foot = QHBoxLayout()
        self.lbl_status = QLabel("Starting…")
        self.lbl_status.setStyleSheet("color:#7b8798; font-size:12px;")
        foot.addWidget(self.lbl_status, 1)

        self.lbl_counts = QLabel("")
        self.lbl_counts.setStyleSheet("color:#7b8798; font-size:12px;")
        foot.addWidget(self.lbl_counts)
        root.addLayout(foot)

        # -- Signals & shortcuts ---------------------------------------------
        worker.transcript_ready.connect(self._on_transcript_event, Qt.QueuedConnection)
        worker.dict_changed.connect(self._on_dict_changed, Qt.QueuedConnection)
        worker.area_changed.connect(self._on_area_changed, Qt.QueuedConnection)
        worker.status_changed.connect(self.lbl_status.setText, Qt.QueuedConnection)

        QShortcut(QKeySequence("Ctrl+Shift+C"), self, self._on_copy)
        QShortcut(QKeySequence("Ctrl+C"), self, self._on_copy)

        self._load_ui_prefs()
        self._update_counts()

    # -- toolbar handlers ----------------------------------------------------
    def _on_show_area(self, on: bool) -> None:
        self.controls.setVisible(on)
        self.tint.setVisible(on)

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

    def _on_show_dict(self, on: bool) -> None:
        self.dict_panel.setVisible(on)
        self.btn_known.setVisible(on)
        self.btn_unknown.setVisible(on)
        self.btn_defined.setVisible(on)

    def _on_filter(self, _on: bool = False) -> None:
        defined_only = self.btn_defined.isChecked()
        self.dict_panel.set_filter(
            self.btn_known.isChecked(), self.btn_unknown.isChecked(), defined_only
        )
        self._save_ui_pref("defined_only", defined_only)
        self._update_counts()

    # -- targeting handlers --------------------------------------------------
    def _on_manual_rect(self, rect: Rect) -> None:
        applied = self.worker.set_manual_rect(rect)
        self.controls.set_rect(applied, manual=True)
        self.tint.set_rect_preview(applied, manual=True)

    def _on_nudge(self, dx: int, dy: int) -> None:
        applied = self.worker.nudge_rect(dx, dy)
        self.controls.set_rect(applied, manual=True)
        self.tint.set_rect_preview(applied, manual=True)

    def _on_auto_hotspot(self) -> None:
        env = self.worker.set_auto_mode()
        self.controls.set_rect(env, manual=False, locked=False)
        self.tint.set_rect_preview(env, manual=False)

    def _on_area_changed(self, snap: AreaSnapshot) -> None:
        self.controls.set_rect(snap.active, manual=snap.manual, locked=snap.locked)
        self.tint.update_snapshot(snap)

    # -- transcript & dictionary sync ----------------------------------------
    def _on_transcript_event(self, ev: TranscriptEvent) -> None:
        self.transcript.apply_event(ev.action, ev.text, ev.token_rows)
        if ev.changed_lemmas:
            self.dict_panel.refresh_lemmas(ev.changed_lemmas)
            self._update_counts()

    def _on_dict_changed(self, lemmas: list[str]) -> None:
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

    def _update_counts(self) -> None:
        k, u = self.dict_panel.counts()
        if self.dict_panel.defined_only:
            hidden = self.dict_panel.undefined_count()
            self.lbl_counts.setText(f"Known: {k}  ·  Unknown: {u}  ({hidden} undefined hidden)")
        else:
            self.lbl_counts.setText(f"Known: {k}  ·  Unknown: {u}")

    # -- preferences ---------------------------------------------------------
    def _load_ui_prefs(self) -> None:
        defined_only = True
        if self._settings_path and os.path.isfile(self._settings_path):
            try:
                with open(self._settings_path, encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("interlinear"):
                    self.btn_interlinear.setChecked(True)
                if isinstance(data.get("defined_only"), bool):
                    defined_only = data["defined_only"]
            except Exception:  # noqa: BLE001
                pass
        self.btn_defined.blockSignals(True)
        self.btn_defined.setChecked(defined_only)
        self.btn_defined.blockSignals(False)
        self.dict_panel.set_filter(
            self.btn_known.isChecked(), self.btn_unknown.isChecked(), defined_only
        )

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
            with open(self._settings_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:  # noqa: BLE001
            pass

    def closeEvent(self, event) -> None:
        self.tint.close()
        self.worker.stop()
        self.worker.wait(2500)
        self.dictionary.close()
        super().closeEvent(event)
