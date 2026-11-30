"""Optional click-through area preview overlay (off by default).

Never painted during normal watching. When the user clicks `Show area`, draws:
  - Green tint + crisp border on the active OCR zone (hotspot or manual box)
  - Faint dashed blue strip on the upper 3-line guard zone (when in auto mode)
  - Translucent red boxes on suppressed static logos/watermarks

Excluded from screen capture on Windows (`WDA_EXCLUDEFROMCAPTURE`) so showing
the area preview never feeds back into OCR.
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
    """Click-through translucent overlay covering the active capture + guard area."""

    def __init__(self, initial: Rect):
        super().__init__(
            None,
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        self._active = initial
        self._guard: Rect | None = None
        self._locked = False
        self._manual = False
        self._ignored_screen: list[tuple[int, int, int, int]] = []
        self._origin = (initial.x, initial.y)
        self._sync_bounds()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        _exclude_from_capture(int(self.winId()))

    def update_snapshot(self, snap: AreaSnapshot) -> None:
        self._active = snap.active
        self._guard = snap.guard
        self._locked = snap.locked
        self._manual = snap.manual
        self._ignored_screen = list(snap.ignored_screen)
        self._sync_bounds()
        if self.isVisible():
            self.update()

    def set_rect_preview(self, rect: Rect, manual: bool = True) -> None:
        self._active = rect
        self._guard = None
        self._manual = manual
        self._locked = manual
        self._sync_bounds()
        if self.isVisible():
            self.update()

    def _sync_bounds(self) -> None:
        rects = [self._active]
        if self._guard is not None:
            rects.append(self._guard)
        x0 = min(r.x for r in rects) - 2
        y0 = min(r.y for r in rects) - 2
        x1 = max(r.x + r.w for r in rects) + 2
        y1 = max(r.y + r.h for r in rects) + 2
        self._origin = (x0, y0)
        self.setGeometry(x0, y0, max(16, x1 - x0), max(16, y1 - y0))

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        ox, oy = self._origin

        # Upper guard strip (watches for 3-line bursts)
        if self._guard is not None:
            gr = QRect(self._guard.x - ox, self._guard.y - oy, self._guard.w, self._guard.h)
            p.fillRect(gr, QColor(110, 175, 255, 18))
            pen = QPen(QColor(110, 175, 255, 110), 1.0, Qt.DashLine)
            p.setPen(pen)
            p.drawRect(gr.adjusted(0, 0, -1, -1))

        # Active OCR zone
        ar = QRect(self._active.x - ox, self._active.y - oy, self._active.w, self._active.h)
        fill = QColor(140, 245, 175, 28) if (self._locked or self._manual) else QColor(245, 210, 110, 24)
        border = QColor(90, 225, 145, 185) if (self._locked or self._manual) else QColor(240, 195, 80, 165)
        p.fillRect(ar, fill)
        p.setPen(QPen(border, 1.5))
        p.drawRect(ar.adjusted(0, 0, -1, -1))

        # Suppressed static logos / watermarks (red)
        for ix, iy, iw, ih in self._ignored_screen:
            ir = QRect(ix - ox - 2, iy - oy - 2, iw + 4, ih + 4)
            p.fillRect(ir, QColor(255, 70, 70, 75))
            p.setPen(QPen(QColor(255, 95, 95, 190), 1.0))
            p.drawRect(ir)
