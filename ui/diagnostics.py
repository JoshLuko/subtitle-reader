"""Ultra-lean event-driven OCR Ticker Tape & live process resource strip.

Zero per-read QWidgets, zero graph plotting, zero background CPU when collapsed:
  - Fixed-stride ring buffer (`deque(maxlen=300)`) painted via O(visible) integer
    index slicing (`event.rect().left()` .. `event.rect().right()`).
  - Strings (`229ms`, `14`, `4 lat`, `-6 rej`, tooltip) are pre-formatted ONCE on
    event arrival so `paintEvent` performs zero string formatting or allocations.
  - 1 Hz timer runs ONLY while visible (`▼`) and invalidates ONLY the `58×16px`
    wait-counter rectangle at the bottom of the single rightmost card.
"""

from __future__ import annotations

from collections import deque
import html
import re
from dataclasses import dataclass
import os
import sys
import time

try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]

from PyQt5.QtCore import QPoint, QRect, Qt, QTimer
from PyQt5.QtGui import QColor, QCursor, QFont, QPainter
from PyQt5.QtWidgets import (
    QAbstractScrollArea,
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from core.worker import DiagEvent


MAX_CARDS = 300
CARD_W = 58
CARD_GAP = 4
STRIDE = CARD_W + CARD_GAP
PAD_L = 6
CARD_TOP = 4
CARD_H = 74
ROW_H = 14


def _fmt_wait(sec: float) -> str:
    if sec < 0.0:
        sec = 0.0
    if sec < 1.0:
        return f"{sec * 1000.0:.0f}ms"
    if sec < 10.0:
        return f"{sec:.2f}s"
    return f"{sec:.1f}s"


def _read_rss_mb() -> float:
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm", "rb") as f:
                parts = f.read().split()
            if len(parts) >= 2:
                pages = int(parts[1])
                return (pages * os.sysconf("SC_PAGE_SIZE")) / 1048576.0
        except Exception:  # noqa: BLE001
            pass
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
            if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / 1048576.0
        except Exception:  # noqa: BLE001
            pass
        return 0.0
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (ru / 1048576.0) if sys.platform == "darwin" else (ru / 1024.0)
    return 0.0


def _proc_cpu_seconds() -> float:
    t = os.times()
    # Includes Python/MNN threads + any child grim screen-capture subprocesses
    return float(t.user + t.system + t.children_user + t.children_system)


@dataclass(slots=True)
class _Card:
    ms_str: str
    tgt_str: str
    lat_str: str
    rej_str: str
    wait_str: str
    finished_mono: float
    outcome: str
    tooltip: str
    blank_hits: int = 1
    total_ms: float = 0.0


class _TickerTape(QAbstractScrollArea):
    """O(visible) horizontal ticker-tape canvas with surgical dirty-rect updates."""

    # Pre-allocated colors & pens (zero QColor allocations inside paintEvent)
    _BG = QColor("#0d1015")
    _EMPTY_FG = QColor("#525d6d")
    _CARD_BG_EMIT = QColor("#161d26")
    _CARD_BD_EMIT = QColor("#2f465e")
    _CARD_BG_HELD = QColor("#12161d")
    _CARD_BD_HELD = QColor("#222a35")
    _CARD_BG_REJ = QColor("#1d1814")
    _CARD_BD_REJ = QColor("#5a4228")

    _FG_MS_EMIT = QColor("#eef3fa")
    _FG_MS_SLOW = QColor("#f2c46d")
    _FG_MS_DIM = QColor("#788496")
    _FG_TGT = QColor("#62cf92")
    _FG_TGT_DIM = QColor("#6c7787")
    _FG_LAT = QColor("#7db4e0")
    _FG_STACK = QColor("#c4a7e7")
    _FG_REJ = QColor("#e08a70")
    _FG_WAIT = QColor("#8d99aa")
    _FG_WAIT_LIVE = QColor("#b8c6d8")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.viewport().setStyleSheet("background:#0d1015;")
        self.setFixedHeight(92)

        f_family = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
        self._font_bold = QFont(f_family, 9)
        self._font_bold.setBold(True)
        self._font_reg = QFont(f_family, 9)

        self._cards: deque[_Card] = deque(maxlen=MAX_CARDS)

    def append_event(self, ev: DiagEvent) -> None:
        self._append_event(ev)
        self._refresh_tooltip()

    def _append_event(self, ev: DiagEvent) -> None:
        was_at_right = self._is_at_right()
        n_before = len(self._cards)
        now_mono = time.monotonic()

        # Stack consecutive zero-recognition ("blank") reads onto the same card!
        if ev.outcome == "blank" and n_before > 0 and self._cards[-1].outcome == "blank":
            prev = self._cards[-1]
            prev.blank_hits += 1
            prev.total_ms += ev.ocr_ms
            avg_ms = prev.total_ms / float(prev.blank_hits)
            prev.ms_str = f"{ev.ocr_ms:.0f}ms"
            prev.lat_str = f"×{prev.blank_hits}"
            prev.wait_str = _fmt_wait(now_mono - prev.finished_mono)
            tip_lines = [
                f"<b>{ev.lang.upper()} · blank ×{prev.blank_hits}</b>"
                f" (last {ev.ocr_ms:.0f} ms · avg {avg_ms:.0f} ms · total {prev.total_ms:.0f} ms)"
            ]
            if ev.mode_h is not None:
                tip_lines.append(f"Typical line height: {ev.mode_h:.1f}px")
            prev.tooltip = "<br>".join(tip_lines)
            if self.isVisible():
                idx = n_before - 1
                x = PAD_L + idx * STRIDE - self.horizontalScrollBar().value()
                self.viewport().update(QRect(x - 1, CARD_TOP - 1, CARD_W + 2, CARD_H + 2))
            return

        # Freeze the previous card's wait counter to the exact pre-read gap
        if n_before > 0:
            prev = self._cards[-1]
            prev.wait_str = _fmt_wait(ev.started_mono - prev.finished_mono)

        tip_lines = [f"<b>{ev.lang.upper()} · {ev.outcome}</b> ({ev.ocr_ms:.0f} ms)"]
        if ev.mode_h is not None:
            tip_lines.append(f"Typical line height: {ev.mode_h:.1f}px")
        if ev.kept_preview:
            tip_lines.append(f"Kept: {html.escape(ev.kept_preview)}")
            latin = re.findall(r"[A-Za-z]+", ev.kept_preview)
            if latin:
                tip_lines.append(f"Latin: {html.escape(' '.join(latin))}")
        if ev.rej_details:
            tip_lines.append("Rejected:")
            tip_lines.extend(f"&nbsp;&nbsp;{html.escape(d)}" for d in ev.rej_details)
            if ev.style_state:
                tip_lines.append(ev.style_state)

        card = _Card(
            ms_str=f"{ev.ocr_ms:.0f}ms",
            tgt_str=str(ev.tgt_chars),
            lat_str=f"{ev.lat_chars} lat" if ev.lat_chars > 0 else "",
            rej_str=f"-{ev.rej_chars} rej" if ev.rej_chars > 0 else "",
            wait_str=_fmt_wait(now_mono - ev.finished_mono),
            finished_mono=ev.finished_mono,
            outcome=ev.outcome,
            tooltip="<br>".join(tip_lines),
            blank_hits=1,
            total_ms=ev.ocr_ms,
        )

        dropped_oldest = n_before == MAX_CARDS
        self._cards.append(card)
        self._sync_scrollbar()

        if not self.isVisible():
            return

        if was_at_right:
            bar = self.horizontalScrollBar()
            old_val = bar.value()
            bar.setValue(bar.maximum())
            if bar.value() != old_val or dropped_oldest:
                # Qt scrolls existing pixels via blitting and only paints exposed strip
                self.viewport().update()
                return

        # Scrollbar didn't move: repaint ONLY the frozen prev card + newly appended card!
        idx_new = len(self._cards) - 1
        idx_lo = max(0, idx_new - 1)
        sx = self.horizontalScrollBar().value()
        x0 = PAD_L + idx_lo * STRIDE - sx
        x1 = PAD_L + idx_new * STRIDE + CARD_W - sx
        self.viewport().update(QRect(x0 - 2, CARD_TOP - 1, (x1 - x0) + 4, CARD_H + 2))

    def tick_live_wait(self) -> None:
        """Update ONLY the 58×16px wait cell at the bottom of the rightmost card."""
        if not self._cards or not self.isVisible():
            return
        last = self._cards[-1]
        new_wait = _fmt_wait(time.monotonic() - last.finished_mono)
        if new_wait == last.wait_str:
            return
        last.wait_str = new_wait
        idx = len(self._cards) - 1
        x = PAD_L + idx * STRIDE - self.horizontalScrollBar().value()
        vw = self.viewport().width()
        if x + CARD_W >= 0 and x <= vw:
            wait_y = CARD_TOP + 3 + 4 * ROW_H
            self.viewport().update(QRect(x, wait_y - 1, CARD_W, ROW_H + 3))

    def _is_at_right(self) -> bool:
        bar = self.horizontalScrollBar()
        return bar.value() >= bar.maximum() - 12

    def _total_width(self) -> int:
        n = len(self._cards)
        return (PAD_L * 2 + n * STRIDE - CARD_GAP) if n > 0 else 0

    def _sync_scrollbar(self) -> None:
        bar = self.horizontalScrollBar()
        vw = max(1, self.viewport().width())
        bar.setPageStep(vw)
        bar.setSingleStep(STRIDE)
        bar.setRange(0, max(0, self._total_width() - vw))

    def resizeEvent(self, event) -> None:
        was_at_right = self._is_at_right()
        super().resizeEvent(event)
        self._sync_scrollbar()
        if was_at_right:
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().maximum())

    def paintEvent(self, event) -> None:
        dirty = event.rect()
        p = QPainter(self.viewport())
        p.fillRect(dirty, self._BG)

        n = len(self._cards)
        if n == 0:
            p.setFont(self._font_reg)
            p.setPen(self._EMPTY_FG)
            p.drawText(
                self.viewport().rect().adjusted(12, 0, -12, 0),
                Qt.AlignVCenter | Qt.AlignLeft,
                "Waiting for OCR reads… (each read appends [ms / chars / lat / -rej / wait])",
            )
            return

        sx = self.horizontalScrollBar().value()
        # O(visible) slice: compute exact card indices intersecting `dirty`
        i0 = max(0, (dirty.left() + sx - PAD_L) // STRIDE)
        i1 = min(n - 1, (dirty.right() + sx - PAD_L) // STRIDE + 1)
        last_idx = n - 1
        cards = self._cards

        for i in range(i0, i1 + 1):
            c = cards[i]
            x = PAD_L + i * STRIDE - sx
            rect = QRect(x, CARD_TOP, CARD_W, CARD_H)
            emitted = c.outcome in ("new", "replace")
            rejected_only = c.outcome == "rejected"

            if emitted:
                bg, bd = self._CARD_BG_EMIT, self._CARD_BD_EMIT
            elif rejected_only:
                bg, bd = self._CARD_BG_REJ, self._CARD_BD_REJ
            else:
                bg, bd = self._CARD_BG_HELD, self._CARD_BD_HELD

            p.fillRect(rect, bg)
            p.setPen(bd)
            p.drawRect(rect.adjusted(0, 0, -1, -1))

            y = CARD_TOP + 2
            # Row 1: ms
            p.setFont(self._font_bold)
            p.setPen(self._FG_MS_EMIT if emitted else (self._FG_MS_SLOW if rejected_only else self._FG_MS_DIM))
            p.drawText(QRect(x, y, CARD_W, ROW_H), Qt.AlignCenter, c.ms_str)

            # Row 2: target script chars kept
            y += ROW_H
            p.setFont(self._font_bold if emitted else self._font_reg)
            p.setPen(self._FG_TGT if emitted else self._FG_TGT_DIM)
            p.drawText(QRect(x, y, CARD_W, ROW_H), Qt.AlignCenter, c.tgt_str)

            # Row 3: Latin chars kept (or ×N hit counter on stacked blank reads)
            y += ROW_H
            if c.lat_str:
                is_stack = c.blank_hits > 1
                p.setFont(self._font_bold if is_stack else self._font_reg)
                p.setPen(self._FG_STACK if is_stack else self._FG_LAT)
                p.drawText(QRect(x, y, CARD_W, ROW_H), Qt.AlignCenter, c.lat_str)

            # Row 4: Rejected chars (blank if 0)
            y += ROW_H
            if c.rej_str:
                p.setFont(self._font_reg)
                p.setPen(self._FG_REJ)
                p.drawText(QRect(x, y, CARD_W, ROW_H), Qt.AlignCenter, c.rej_str)

            # Row 5: Wait until next read (live-ticking on rightmost card)
            y += ROW_H
            p.setFont(self._font_reg)
            p.setPen(self._FG_WAIT_LIVE if i == last_idx else self._FG_WAIT)
            p.drawText(QRect(x, y, CARD_W, ROW_H), Qt.AlignCenter, c.wait_str)

    def _card_at(self, pos: QPoint) -> _Card | None:
        if not (CARD_TOP <= pos.y() <= CARD_TOP + CARD_H):
            return None
        rel_x = pos.x() + self.horizontalScrollBar().value() - PAD_L
        if rel_x < 0:
            return None
        idx, rem = divmod(rel_x, STRIDE)
        if rem <= CARD_W and 0 <= idx < len(self._cards):
            return self._cards[idx]
        return None

    def mouseMoveEvent(self, event) -> None:
        c = self._card_at(event.pos())
        if c is not None:
            QToolTip.showText(event.globalPos(), c.tooltip, self)
        else:
            QToolTip.hideText()

    def _refresh_tooltip(self) -> None:
        """Re-sync an open tooltip with the card now under a stationary pointer
        (cards scroll under it as reads arrive; Qt only updates on mouse move)."""
        if not QToolTip.isVisible() or not self.isVisible():
            return
        gpos = QCursor.pos()
        vpos = self.viewport().mapFromGlobal(gpos)
        if not self.viewport().rect().contains(vpos):
            return
        c = self._card_at(vpos)
        if c is not None:
            QToolTip.showText(gpos, c.tooltip, self)
        else:
            QToolTip.hideText()


class DiagnosticsStrip(QWidget):
    """Collapsible 1-row diagnostics bar: pinned CPU/RSS/Mode dock + OCR ticker tape."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            "DiagnosticsStrip { background:#0d1015; border:1px solid #222b36; border-radius:6px; }"
            "QLabel { background:transparent; color:#9aa6b8; font-size:11px; }"
        )

        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 3, 6, 3)
        lay.setSpacing(8)

        # Left pinned resource dock
        dock = QVBoxLayout()
        dock.setContentsMargins(0, 2, 6, 2)
        dock.setSpacing(2)
        self.lbl_cpu = QLabel("CPU   0.0%")
        self.lbl_rss = QLabel("RSS    — MB")
        self.lbl_mode = QLabel("Mode   — px")
        for lbl in (self.lbl_cpu, self.lbl_rss, self.lbl_mode):
            lbl.setFixedWidth(96)
            dock.addWidget(lbl)
        dock.addStretch(1)
        lay.addLayout(dock)

        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color:#1f2732;")
        lay.addWidget(sep)

        self.tape = _TickerTape(self)
        lay.addWidget(self.tape, 1)

        self._ncores = max(1, os.cpu_count() or 1)
        self._last_cpu_s = _proc_cpu_seconds()
        self._last_wall_s = time.monotonic()
        self._mode_h: float | None = None
        self._prev_texts = ("", "", "")

        # 1 Hz timer ONLY active while drawer is visible (0% idle cost when collapsed)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._on_tick)

    def append_event(self, ev: DiagEvent) -> None:
        self._mode_h = ev.mode_h
        self.tape.append_event(ev)
        if self.isVisible():
            self._update_mode_label()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # Reset CPU baseline so opening after hours doesn't average across the closed period
        self._last_cpu_s = _proc_cpu_seconds()
        self._last_wall_s = time.monotonic()
        self._refresh_dock(initial=True)
        self.tape.tick_live_wait()
        self.tape._sync_scrollbar()
        self.tape.horizontalScrollBar().setValue(self.tape.horizontalScrollBar().maximum())
        if not self._timer.isActive():
            self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _on_tick(self) -> None:
        self._refresh_dock(initial=False)
        self.tape.tick_live_wait()

    def _update_mode_label(self) -> None:
        m_txt = f"Mode  {self._mode_h:.0f} px" if self._mode_h is not None else "Mode   — px"
        if m_txt != self._prev_texts[2]:
            self._prev_texts = (self._prev_texts[0], self._prev_texts[1], m_txt)
            self.lbl_mode.setText(m_txt)

    def _refresh_dock(self, initial: bool) -> None:
        now_wall = time.monotonic()
        now_cpu = _proc_cpu_seconds()
        dt = now_wall - self._last_wall_s
        if not initial and dt > 0.05:
            dcpu = max(0.0, now_cpu - self._last_cpu_s)
            pct_sys = min(100.0, (dcpu / (dt * self._ncores)) * 100.0)
            pct_core = (dcpu / dt) * 100.0
            c_txt = f"CPU  {pct_sys:4.1f}%"
            self.lbl_cpu.setToolTip(
                f"This app + child capture: {pct_sys:.1f}% of {self._ncores}-core CPU ({pct_core:.1f}% 1-core)"
            )
        else:
            c_txt = self._prev_texts[0] or "CPU   0.0%"
        self._last_cpu_s = now_cpu
        self._last_wall_s = now_wall

        r_txt = f"RSS { _read_rss_mb():4.0f} MB"
        m_txt = f"Mode  {self._mode_h:.0f} px" if self._mode_h is not None else "Mode   — px"

        if c_txt != self._prev_texts[0]:
            self.lbl_cpu.setText(c_txt)
        if r_txt != self._prev_texts[1]:
            self.lbl_rss.setText(r_txt)
        if m_txt != self._prev_texts[2]:
            self.lbl_mode.setText(m_txt)
        self._prev_texts = (c_txt, r_txt, m_txt)
