"""Optional click-through area preview overlay (off by default).

Never painted during normal watching. When the user clicks `Show area`, draws
a crisp green tint + border on the manual OCR capture zone (zero spatial
"no-look" rectangles).
"""

from __future__ import annotations

import sys

from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from core.capture import Rect
from core.worker import AreaSnapshot


def _exclude_from_capture(hwnd: int) -> None:
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes

        WDA_EXCLUDEFROMCAPTURE = 0x00000011
        ctypes.windll.user32.SetWindowDisplayAffinity(int(hwnd), WDA_EXCLUDEFROMCAPTURE)
    except Exception:  # noqa: BLE001
        pass


class AreaTintOverlay(QWidget):
    """Click-through translucent overlay covering the capture area."""

    def __init__(self, initial: Rect):
        flags = (
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus
            | (Qt.Tool if sys.platform.startswith("win") else Qt.X11BypassWindowManagerHint)
        )
        super().__init__(None, flags)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        self._active = initial
        self._origin = (initial.x, initial.y)
        self._geom = (initial.x, initial.y, max(16, initial.w), max(16, initial.h))
        self._sync_bounds()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        _exclude_from_capture(int(self.winId()))
        self.setGeometry(*self._geom)
        self.raise_()

    def update_snapshot(self, snap: AreaSnapshot) -> None:
        self._active = snap.active
        self._sync_bounds()
        if self.isVisible():
            self.update()

    def set_rect_preview(self, rect: Rect) -> None:
        self._active = rect
        self._sync_bounds()
        if self.isVisible():
            self.update()

    def _sync_bounds(self) -> None:
        r = self._active
        pad = 2 if sys.platform.startswith("win") else 4
        x0 = r.x - pad
        y0 = r.y - pad
        x1 = r.x + r.w + pad
        y1 = r.y + r.h + pad
        self._origin = (x0, y0)
        self._geom = (x0, y0, max(16, x1 - x0), max(16, y1 - y0))
        self.setGeometry(*self._geom)
        if self.isVisible():
            self.raise_()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        ox, oy = self._origin
        is_win = sys.platform.startswith("win")

        ar = QRect(self._active.x - ox, self._active.y - oy, self._active.w, self._active.h)
        fill = QColor(140, 245, 175, 22)
        border = QColor(90, 225, 145, 185)
        if is_win:
            # Windows excludes this window from capture; elsewhere (grim) the overlay is
            # in every screenshot, so the capture area stays unpainted (border only,
            # drawn outside it) to keep OCR pixels and learned text colour untinted.
            p.fillRect(ar, fill)
            p.setPen(QPen(border, 1.5))
            p.drawRect(ar.adjusted(0, 0, -1, -1))
        else:
            p.setPen(QPen(border, 1.5))
            p.drawRect(ar.adjusted(-2, -2, 2, 2))
