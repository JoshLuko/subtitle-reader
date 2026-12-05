"""Targeting box precision controls: X, Y, W, H text inputs + 15px D-pad + Auto."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QIntValidator
from PyQt5.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from core.capture import Rect


NUDGE_STEP_PX = 15


class TargetingControls(QWidget):
    """Compact control bar for exact targeting box positioning and Auto Hotspot."""

    rect_submitted = pyqtSignal(object)   # Rect
    nudged = pyqtSignal(int, int)         # (dx, dy)
    auto_requested = pyqtSignal()

    def __init__(self, initial: Rect, parent=None):
        super().__init__(parent)
        self._updating = False
        self._current_rect = initial

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(10)

        self.setStyleSheet(
            "TargetingControls { background:#141920; border:1px solid #26303d; border-radius:6px; }"
            "QLabel { color:#8d99aa; font-size:12px; background:transparent; }"
            "QLineEdit { background:#0e1217; color:#e6ebf2; border:1px solid #2b3543;"
            "  border-radius:4px; padding:2px 5px; font-size:12px; min-width:52px; max-width:60px; }"
            "QLineEdit:focus { border-color:#4b9e72; }"
            "QPushButton.dpad { background:#1c232d; border:1px solid #2d3746; border-radius:4px;"
            "  font-size:12px; font-weight:bold; min-width:26px; max-width:26px;"
            "  min-height:22px; max-height:22px; padding:0; }"
            "QPushButton.dpad:hover { background:#273241; border-color:#4b9e72; }"
            "QPushButton.dpad:pressed { background:#2d4a3a; }"
        )

        # 4 numeric text inputs: X, Y (top-left) and W, H (dimensions)
        self.ed_x = self._make_input("Top-left X coordinate (px)")
        self.ed_y = self._make_input("Top-left Y coordinate (px)")
        self.ed_w = self._make_input("Targeting box width (px)")
        self.ed_h = self._make_input("Targeting box height (px)")

        fields = QHBoxLayout()
        fields.setSpacing(6)
        for lbl, ed in (("X", self.ed_x), ("Y", self.ed_y), ("W", self.ed_w), ("H", self.ed_h)):
            fields.addWidget(QLabel(lbl))
            fields.addWidget(ed)
        lay.addLayout(fields)

        # Directional pad moving top-left (X, Y) by 15px per click
        dpad_wrap = QWidget()
        dpad_wrap.setStyleSheet("background:transparent;")
        dpad = QGridLayout(dpad_wrap)
        dpad.setContentsMargins(0, 0, 0, 0)
        dpad.setSpacing(2)

        btn_up = self._make_dpad("▲", f"Move top-left up {NUDGE_STEP_PX}px", 0, -NUDGE_STEP_PX)
        btn_dn = self._make_dpad("▼", f"Move top-left down {NUDGE_STEP_PX}px", 0, NUDGE_STEP_PX)
        btn_lt = self._make_dpad("◀", f"Move top-left left {NUDGE_STEP_PX}px", -NUDGE_STEP_PX, 0)
        btn_rt = self._make_dpad("▶", f"Move top-left right {NUDGE_STEP_PX}px", NUDGE_STEP_PX, 0)
        lbl_step = QLabel(f"{NUDGE_STEP_PX}px")
        lbl_step.setAlignment(Qt.AlignCenter)
        lbl_step.setStyleSheet("color:#5f6b7b; font-size:10px; background:transparent;")

        dpad.addWidget(btn_up, 0, 1)
        dpad.addWidget(btn_lt, 1, 0)
        dpad.addWidget(lbl_step, 1, 1)
        dpad.addWidget(btn_rt, 1, 2)
        dpad.addWidget(btn_dn, 2, 1)
        lay.addWidget(dpad_wrap)

        # Mode badge + Auto Hotspot reset button
        self.mode_lbl = QLabel("Auto")
        self.mode_lbl.setStyleSheet("color:#62cf92; font-size:12px; font-weight:bold; background:transparent;")
        lay.addWidget(self.mode_lbl)

        self.btn_auto = QPushButton("Auto Hotspot")
        self.btn_auto.setToolTip("Return to automatic subtitle hotspot detection")
        self.btn_auto.clicked.connect(self.auto_requested.emit)
        lay.addWidget(self.btn_auto)

        lay.addStretch(1)
        self.set_rect(initial, manual=False)

    def _make_input(self, tip: str) -> QLineEdit:
        ed = QLineEdit()
        ed.setValidator(QIntValidator(-10000, 20000, self))
        ed.setToolTip(tip)
        ed.setAlignment(Qt.AlignRight)
        ed.returnPressed.connect(self._emit_rect)
        ed.editingFinished.connect(lambda e=ed: self._on_edit_finished(e))
        return ed

    def _on_edit_finished(self, ed: QLineEdit) -> None:
        # Only submit on focus-out when the user actually typed a change
        if ed.isModified():
            self._emit_rect()

    def _make_dpad(self, text: str, tip: str, dx: int, dy: int) -> QPushButton:
        btn = QPushButton(text)
        btn.setProperty("class", "dpad")
        btn.setObjectName("dpad")
        btn.setStyleSheet(
            "QPushButton { background:#1c232d; border:1px solid #2d3746; border-radius:4px;"
            " font-size:11px; min-width:24px; max-width:24px; min-height:20px; max-height:20px; padding:0; }"
            "QPushButton:hover { background:#273241; border-color:#4b9e72; }"
            "QPushButton:pressed { background:#2d4a3a; }"
        )
        btn.setToolTip(tip)
        btn.setAutoRepeat(True)
        btn.setAutoRepeatDelay(300)
        btn.setAutoRepeatInterval(85)
        btn.clicked.connect(lambda: self.nudged.emit(dx, dy))
        return btn

    def set_rect(self, rect: Rect, manual: bool, locked: bool = False) -> None:
        self._current_rect = rect
        # Don't clobber active typing
        if any(ed.hasFocus() for ed in (self.ed_x, self.ed_y, self.ed_w, self.ed_h)):
            return
        self._updating = True
        try:
            self.ed_x.setText(str(rect.x))
            self.ed_y.setText(str(rect.y))
            self.ed_w.setText(str(rect.w))
            self.ed_h.setText(str(rect.h))
            for ed in (self.ed_x, self.ed_y, self.ed_w, self.ed_h):
                ed.setModified(False)
            if manual:
                self.mode_lbl.setText("Manual")
                self.mode_lbl.setStyleSheet("color:#f2c46d; font-size:12px; font-weight:bold; background:transparent;")
            elif locked:
                self.mode_lbl.setText("Hotspot Locked")
                self.mode_lbl.setStyleSheet("color:#62cf92; font-size:12px; font-weight:bold; background:transparent;")
            else:
                self.mode_lbl.setText("Discovering…")
                self.mode_lbl.setStyleSheet("color:#8db4d8; font-size:12px; font-weight:bold; background:transparent;")
        finally:
            self._updating = False

    def _emit_rect(self) -> None:
        if self._updating:
            return
        try:
            x = int(self.ed_x.text())
            y = int(self.ed_y.text())
            w = max(40, int(self.ed_w.text()))
            h = max(24, int(self.ed_h.text()))
        except ValueError:
            return
        for ed in (self.ed_x, self.ed_y, self.ed_w, self.ed_h):
            ed.setModified(False)
        rect = Rect(x, y, w, h)
        if rect == self._current_rect:
            return
        self._current_rect = rect
        self.rect_submitted.emit(rect)
