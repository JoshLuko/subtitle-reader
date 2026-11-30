"""Background pipeline thread: capture -> gate -> hotspot/guard -> OCR -> rules -> dictionary.

All heavy work (screen grab, edge gating, PP-OCRv5 inference, pymorphy3,
glossary lookup, SQLite writes) runs strictly on this thread so the Qt GUI
stays instantaneous.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time

import numpy as np
from PyQt5.QtCore import QMutex, QMutexLocker, QThread, pyqtSignal

from .capture import Rect, ScreenCapture
from .dictionary import PersonalDictionary, WordToken
from .gate import ChangeGate, guard_has_new_text
from .ocr import OcrEngine
from .region import RegionManager
from .rules import (
    classify_transition,
    clean_line,
    has_cyrillic,
    is_player_ui,
    known_word_ratio,
    line_key,
    stitch_wrapped_hyphens,
)
from .static import OcrBox, StaticFilter


log = logging.getLogger("russian_v3")


@dataclass
class TranscriptEvent:
    action: str                         # "new" | "replace" | "scroll"
    text: str
    token_rows: list[list[WordToken]]
    changed_lemmas: list[str]
    ocr_ms: float


@dataclass
class AreaSnapshot:
    active: Rect
    guard: Rect | None
    locked: bool
    manual: bool
    ignored_screen: list[tuple[int, int, int, int]]


class PipelineWorker(QThread):
    transcript_ready = pyqtSignal(object)   # TranscriptEvent
    area_changed = pyqtSignal(object)       # AreaSnapshot
    status_changed = pyqtSignal(str)

    CADENCE_MS = 50                         # 20 Hz cheap poll -> <=25ms avg reveal wait
    CONFIRM_DELAY_S = 0.18                  # Fade-in tie-breaker confirm delay
    CONFIRM_CONF_THR = 0.88

    def __init__(
        self,
        region_mgr: RegionManager,
        dictionary: PersonalDictionary,
        engine: OcrEngine | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.region_mgr = region_mgr
        self.dictionary = dictionary
        self.engine = engine or OcrEngine()
        self.capture = ScreenCapture()
        self.gate = ChangeGate()
        self.static_filter = StaticFilter()

        self._mutex = QMutex()
        self._running = False
        self._paused = False
        self._last_text = ""
        self._last_seen = 0.0
        self._last_conf = 1.0
        self._last_ratio = 0.0
        self._pending_confirm_at = 0.0
        self._prev_guard_mask: np.ndarray | None = None
        self._last_area_sig: tuple | None = None

    # -- live controls (thread-safe) -----------------------------------------
    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def stop(self) -> None:
        self._running = False

    def set_manual_rect(self, rect: Rect) -> Rect:
        with QMutexLocker(self._mutex):
            r = self.region_mgr.set_manual(rect)
            self.gate.reset()
            self._prev_guard_mask = None
            return r

    def nudge_rect(self, dx: int, dy: int) -> Rect:
        with QMutexLocker(self._mutex):
            r = self.region_mgr.nudge(dx, dy)
            self.gate.reset()
            self._prev_guard_mask = None
            return r

    def set_auto_mode(self) -> Rect:
        with QMutexLocker(self._mutex):
            r = self.region_mgr.set_auto()
            self.gate.reset()
            self.static_filter.reset()
            self._prev_guard_mask = None
            return r

    # -- main loop -----------------------------------------------------------
    def run(self) -> None:
        self._running = True
        self.status_changed.emit("Loading PP-OCRv5 eslav & Russian glossary…")
        try:
            self.dictionary.glossary.ensure()
            self.engine.load()
        except Exception as exc:  # noqa: BLE001
            log.exception("Engine startup failed")
            self.status_changed.emit(f"Startup error: {exc}")
            return

        self.status_changed.emit(f"Ready ({self.engine.backend_name}) · Auto hotspot")
        log.info("Worker started (%s)", self.engine.backend_name)

        while self._running:
            t0 = time.perf_counter()
            if self._paused:
                self._sleep_rest(t0)
                continue
            try:
                self._step()
            except Exception as exc:  # noqa: BLE001
                log.exception("Pipeline step error")
                self.status_changed.emit(f"Error: {exc}")
                QThread.msleep(400)
            self._sleep_rest(t0)

        self.capture.close()
        self.status_changed.emit("Stopped")

    def _sleep_rest(self, t0: float) -> None:
        rem = self.CADENCE_MS - (time.perf_counter() - t0) * 1000.0
        if rem > 1.0:
            QThread.msleep(int(rem))

    # -- single cycle --------------------------------------------------------
    def _step(self) -> None:
        now = time.monotonic()
        with QMutexLocker(self._mutex):
            plan = self.region_mgr.plan(now)

        raw_env = self.capture.grab(plan.envelope)

        # Slice active hot zone from the grabbed envelope (zero extra grab!)
        ax = plan.active.x - plan.envelope.x
        ay = plan.active.y - plan.envelope.y
        active_raw = raw_env[ay : ay + plan.active.h, ax : ax + plan.active.w]

        verdict = self.gate.evaluate(active_raw, now)

        # Check upper guard strip for sudden 3-line YouTube bursts
        guard_triggered = False
        if plan.upper_guard is not None:
            gx = plan.upper_guard.x - plan.envelope.x
            gy = plan.upper_guard.y - plan.envelope.y
            guard_raw = raw_env[
                gy : gy + plan.upper_guard.h, gx : gx + plan.upper_guard.w
            ]
            guard_triggered, self._prev_guard_mask = guard_has_new_text(
                guard_raw, self._prev_guard_mask
            )

        # Check if a fade-in confirm retry is due
        confirm_due = bool(self._pending_confirm_at and now >= self._pending_confirm_at)
        if not verdict.should_ocr and not guard_triggered and not confirm_due:
            self._publish_area(plan, [])
            return

        if confirm_due:
            self._pending_confirm_at = 0.0

        # Choose crop: expand upward immediately if upper guard fired
        crop_rect = plan.active
        crop_raw = active_raw
        if guard_triggered and plan.upper_guard is not None:
            crop_rect = plan.envelope
            crop_raw = raw_env

        t_ocr = time.perf_counter()
        bgr = self.capture.to_bgr(crop_raw)
        boxes = self.engine.read(bgr)

        # If a detected box crowds top or side edges of hot zone, widen once this cycle
        raw_rects = [(b.x0, b.y0, b.x1, b.y1) for b in boxes]
        with QMutexLocker(self._mutex):
            need_up = (not guard_triggered) and self.region_mgr.crowds_top(raw_rects)
            need_wide = self.region_mgr.crowds_sides(raw_rects, crop_rect.w)
            if need_up:
                crop_rect = self.region_mgr.expanded_up(crop_rect)
            if need_wide:
                crop_rect = self.region_mgr.expanded_wide(crop_rect)

        if need_up or need_wide:
            bgr = self.capture.to_bgr(self.capture.grab(crop_rect))
            boxes = self.engine.read(bgr)

        ocr_ms = (time.perf_counter() - t_ocr) * 1000.0

        # Filter static watermarks & logos in screen coordinates
        kept, ignored_screen = self.static_filter.filter(boxes, crop_rect.x, crop_rect.y, now)

        # Filter outlier glyph heights once subtitle line height is learned
        with QMutexLocker(self._mutex):
            kept = [b for b in kept if self.region_mgr.height_ok(b.height)]

        # Group into top-to-bottom, left-to-right subtitle rows
        rows, cyr_rects = self._group_rows(kept)

        with QMutexLocker(self._mutex):
            if cyr_rects:
                self.region_mgr.observe(crop_rect, cyr_rects, now)
            plan_after = self.region_mgr.plan(now)

        self._publish_area(plan_after, ignored_screen)

        if not rows:
            self.gate.accept(verdict.edges, had_text=False, now=now)
            return

        cleaned_rows: list[str] = []
        used_scores: list[float] = []
        for row in rows:
            joined = " ".join(b.text for b in row)
            cl = clean_line(joined, self.dictionary.glossary)
            if cl and not is_player_ui(cl):
                cleaned_rows.append(cl)
                used_scores.extend(b.score for b in row)

        if not cleaned_rows:
            self.gate.accept(verdict.edges, had_text=False, now=now)
            return

        text = stitch_wrapped_hyphens("\n".join(cleaned_rows))
        min_conf = min(used_scores) if used_scores else 1.0
        ratio = known_word_ratio(text, self.dictionary.glossary)

        self.gate.accept(verdict.edges, had_text=True, now=now)

        # If this was a fade-in confirm read, only replace if dictionary quality improved
        if confirm_due and not verdict.should_ocr and not guard_triggered:
            if (
                line_key(text) != line_key(self._last_text)
                and (ratio > self._last_ratio + 0.05 or (ratio >= self._last_ratio and min_conf > self._last_conf + 0.05))
            ):
                changed = self.dictionary.add_from(text, self._last_text)
                tokens = self.dictionary.tokenize_for_transcript(text)
                self._last_text = text
                self._last_conf = min_conf
                self._last_ratio = ratio
                self._last_seen = now
                self.transcript_ready.emit(
                    TranscriptEvent("replace", text, tokens, changed, ocr_ms)
                )
            return

        action, out_text, delta_base = classify_transition(
            self._last_text,
            text,
            now - self._last_seen,
            min_conf,
            prev_conf=self._last_conf,
            prev_ratio=self._last_ratio,
            new_ratio=ratio,
        )
        if action == "same":
            self._last_seen = now
            return

        changed = self.dictionary.add_from(out_text, delta_base)
        tokens = self.dictionary.tokenize_for_transcript(out_text)

        self._last_text = text
        self._last_seen = now
        self._last_conf = min_conf
        self._last_ratio = ratio

        # Skip redundant confirm retry when every word is already a clean dictionary hit
        if (ratio < 1.0 and ratio < 0.90) or (ratio < 1.0 and min_conf < self.CONFIRM_CONF_THR) or min_conf < 0.75:
            self._pending_confirm_at = now + self.CONFIRM_DELAY_S

        mode_str = (
            "Manual"
            if plan_after.manual
            else ("Hotspot locked" if plan_after.locked else "Discovering zone…")
        )
        self.status_changed.emit(
            f"{mode_str} · {ocr_ms:.0f} ms · {plan_after.active.w}×{plan_after.active.h}"
        )
        log.info("LINE[%s %.0fms conf=%.2f ratio=%.2f] %s", action, ocr_ms, min_conf, ratio, out_text.replace("\n", " / "))
        self.transcript_ready.emit(
            TranscriptEvent(action, out_text, tokens, changed, ocr_ms)
        )

    @staticmethod
    def _group_rows(
        boxes: list[OcrBox],
    ) -> tuple[list[list[OcrBox]], list[tuple[float, float, float, float]]]:
        """Group detected boxes into reading-order rows anchored on Cyrillic content."""
        cyr = [b for b in boxes if has_cyrillic(b.text)]
        if not cyr:
            return [], []

        top = min(b.y0 for b in cyr)
        bot = max(b.y1 for b in cyr)
        med_h = float(np.median([b.height for b in cyr]))

        # Keep non-Cyrillic boxes (English names, numbers, >>) sitting within the subtitle block
        keep = [
            b
            for b in boxes
            if has_cyrillic(b.text)
            or (b.y1 >= top - med_h * 0.55 and b.y0 <= bot + med_h * 0.55)
        ]
        keep.sort(key=lambda b: b.cy)

        rows: list[list[OcrBox]] = []
        row_centers: list[float] = []
        for b in keep:
            if rows and abs(b.cy - row_centers[-1]) < med_h * 0.55:
                rows[-1].append(b)
                row_centers[-1] = sum(x.cy for x in rows[-1]) / len(rows[-1])
            else:
                rows.append([b])
                row_centers.append(b.cy)

        for r in rows:
            r.sort(key=lambda b: b.x0)

        cyr_rects = [(b.x0, b.y0, b.x1, b.y1) for b in cyr]
        return rows, cyr_rects

    def _publish_area(self, plan, ignored_screen: list[tuple[int, int, int, int]]) -> None:
        sig = (
            plan.active.as_tuple(),
            plan.upper_guard.as_tuple() if plan.upper_guard else None,
            plan.locked,
            plan.manual,
            tuple(ignored_screen),
        )
        if sig != self._last_area_sig:
            self._last_area_sig = sig
            self.area_changed.emit(
                AreaSnapshot(
                    plan.active, plan.upper_guard, plan.locked, plan.manual, ignored_screen
                )
            )
