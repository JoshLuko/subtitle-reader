"""Background pipeline thread: capture -> gate -> hotspot/guard -> OCR -> rules -> dictionary.

All heavy work (screen grab, edge gating, PP-OCRv5 inference, pymorphy3,
glossary lookup, SQLite writes) runs strictly on this thread so the Qt GUI
stays instantaneous.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import queue
import threading
import time

import numpy as np
from PyQt5.QtCore import QMutex, QMutexLocker, QThread, pyqtSignal

from .capture import Rect, ScreenCapture
from .dictionary import PersonalDictionary, WordToken
from .gate import ChangeGate, guard_has_new_text
from .ocr import OcrEngine
from .region import RegionManager
from .rules import (
    clean_line,
    has_cyrillic,
    is_player_ui,
    known_word_ratio,
    stitch_wrapped_hyphens,
)
from .static import OcrBox, StaticFilter
from .static_mask import StaticPixelSuppressor
from .stream import SubtitleStream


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
    dict_changed = pyqtSignal(list)         # lemmas flushed on silence/empty
    area_changed = pyqtSignal(object)       # AreaSnapshot
    status_changed = pyqtSignal(str)

    CADENCE_MS = 50                         # 20 Hz cheap poll on mss -> <=25ms avg reveal wait
    WAYLAND_EMPTY_SLEEP_MS = 90             # Calm idle wait when no subtitles are visible
    WAYLAND_HELD_SLEEP_MS = 50              # Responsive wake when a steady subtitle changes
    WAYLAND_ACTIVE_CADENCE_MS = 0           # Zero artificial delay while subtitles are actively streaming
    SLOW_OCR_CONFIRM_MS = 450.0             # Skip marginal confirm re-reads on slow Pi frames
    CONFIRM_DELAY_S = 0.14                  # Fast cleanup pass for initial messy frames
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
        self.pixel_suppressor = StaticPixelSuppressor()
        self.stream = SubtitleStream(dictionary.glossary)

        self._mutex = QMutex()
        self._running = False
        self._paused = False
        self._pending_confirm_at = 0.0
        self._prev_guard_mask: np.ndarray | None = None
        self._pixel_rect: Rect | None = None
        self._last_area_sig: tuple | None = None
        self._dict_q: queue.Queue[str | None] = queue.Queue()
        self._dict_thread: threading.Thread | None = None

    def _start_dict_writer(self) -> None:
        if self._dict_thread is not None and self._dict_thread.is_alive():
            return

        def _loop() -> None:
            while True:
                item = self._dict_q.get()
                if item is None:
                    break
                # Drain any queued batches together so SQLite commits stay lean
                batch = [item]
                while True:
                    try:
                        nxt = self._dict_q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._dict_q.put(None)
                        break
                    batch.append(nxt)
                try:
                    changed = self.dictionary.add_from(" ".join(batch))
                    if changed:
                        self.dict_changed.emit(changed)
                except Exception:  # noqa: BLE001
                    log.exception("Async dictionary update failed")

        self._dict_thread = threading.Thread(target=_loop, name="dict-writer", daemon=True)
        self._dict_thread.start()

    def _stop_dict_writer(self) -> None:
        if self._dict_thread is not None and self._dict_thread.is_alive():
            self._dict_q.put(None)
            self._dict_thread.join(timeout=1.5)
        self._dict_thread = None

    def _enqueue_dict_words(self, words: list[str]) -> None:
        if words:
            self._dict_q.put(" ".join(words))

    # -- live controls (thread-safe) -----------------------------------------
    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def stop(self) -> None:
        self._running = False

    def clear_stream(self) -> None:
        with QMutexLocker(self._mutex):
            self.stream.reset()
            self.gate.reset()
            self.engine.reset_cache()

    def set_manual_rect(self, rect: Rect) -> Rect:
        with QMutexLocker(self._mutex):
            r = self.region_mgr.set_manual(rect)
            self.gate.reset()
            self.engine.reset_cache()
            self.capture.cancel_prefetch()
            self.pixel_suppressor.reset()
            self._pixel_rect = None
            self._prev_guard_mask = None
            return r

    def nudge_rect(self, dx: int, dy: int) -> Rect:
        with QMutexLocker(self._mutex):
            r = self.region_mgr.nudge(dx, dy)
            self.gate.reset()
            self.engine.reset_cache()
            self.capture.cancel_prefetch()
            self.pixel_suppressor.reset()
            self._pixel_rect = None
            self._prev_guard_mask = None
            return r

    def set_auto_mode(self) -> Rect:
        with QMutexLocker(self._mutex):
            r = self.region_mgr.set_auto()
            self.gate.reset()
            self.engine.reset_cache()
            self.capture.cancel_prefetch()
            self.static_filter.reset()
            self.pixel_suppressor.reset()
            self._pixel_rect = None
            self._prev_guard_mask = None
            return r

    # -- main loop -----------------------------------------------------------
    def run(self) -> None:
        self._running = True
        self._start_dict_writer()
        self.status_changed.emit("Loading PP-OCRv5 eslav & Russian glossary…")
        try:
            self.dictionary.glossary.ensure()
            self.engine.load()
        except Exception as exc:  # noqa: BLE001
            log.exception("Engine startup failed")
            self.status_changed.emit(f"Startup error: {exc}")
            self._stop_dict_writer()
            return

        self.status_changed.emit(f"Ready ({self.engine.backend_name}) · Auto hotspot")
        log.info("Worker started (%s)", self.engine.backend_name)

        while self._running:
            t0 = time.perf_counter()
            if self._paused:
                self.capture.cancel_prefetch()
                QThread.msleep(150 if self.capture.is_wayland else self.CADENCE_MS)
                continue
            step_state = "empty"
            try:
                step_state = self._step()
            except Exception as exc:  # noqa: BLE001
                log.exception("Pipeline step error")
                self.status_changed.emit(f"Error: {exc}")
                QThread.msleep(300)
            self._sleep_rest(t0, step_state)

        self.capture.close()
        self._stop_dict_writer()
        self.status_changed.emit("Stopped")

    def _sleep_rest(self, t0: float, step_state: str = "empty") -> None:
        if self.capture.is_wayland:
            if step_state == "empty":
                QThread.msleep(self.WAYLAND_EMPTY_SLEEP_MS)
                return
            if step_state == "held":
                QThread.msleep(self.WAYLAND_HELD_SLEEP_MS)
                return
            rem = self.WAYLAND_ACTIVE_CADENCE_MS - (time.perf_counter() - t0) * 1000.0
        else:
            rem = self.CADENCE_MS - (time.perf_counter() - t0) * 1000.0
        if rem > 1.0:
            QThread.msleep(int(rem))

    # -- single cycle --------------------------------------------------------
    def _step(self) -> str:
        now = time.monotonic()
        with QMutexLocker(self._mutex):
            plan = self.region_mgr.plan(now)

        raw_env = self.capture.grab(plan.envelope)

        # Slice active hot zone from the grabbed envelope (zero extra grab!)
        ax = plan.active.x - plan.envelope.x
        ay = plan.active.y - plan.envelope.y
        active_raw = raw_env[ay : ay + plan.active.h, ax : ax + plan.active.w]

        if self._pixel_rect != plan.active:
            self.pixel_suppressor.reset()
            self._pixel_rect = plan.active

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
            if verdict.reason == "empty":
                self._flush_empty(now)
            self._publish_area(plan, self.pixel_suppressor.locked_rects_screen(plan.active.x, plan.active.y))
            return verdict.reason

        if confirm_due:
            self._pending_confirm_at = 0.0

        # Choose crop: expand upward immediately if upper guard fired
        crop_rect = plan.active
        crop_raw = active_raw
        if guard_triggered and plan.upper_guard is not None:
            crop_rect = plan.envelope
            crop_raw = raw_env

        t_ocr = time.perf_counter()
        raw_bgr = self.capture.to_bgr(crop_raw)
        # Selectively dissolve exposed pixels inside confirmed static-logo patches only
        bgr = (
            self.pixel_suppressor.clean_for_ocr(raw_bgr, now)
            if crop_rect == plan.active
            else raw_bgr
        )
        # Overlap next Wayland grim capture with MNN inference so the next cycle has ~0ms grab wait!
        if self.capture.is_wayland and plan.locked:
            self.capture.prefetch(plan.envelope)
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
            self.capture.cancel_prefetch()
            bgr = self.capture.to_bgr(self.capture.grab(crop_rect))
            boxes = self.engine.read(bgr)

        ocr_ms = (time.perf_counter() - t_ocr) * 1000.0

        # Filter static watermarks & logos in screen coordinates
        kept, box_ignored = self.static_filter.filter(boxes, crop_rect.x, crop_rect.y, now)
        # Hand newly confirmed static text boxes to the surgical pixel suppressor so DBNet
        # won't merge them with adjacent subtitles on future frames
        if box_ignored and crop_rect == plan.active:
            local_locks = [
                (sx - plan.active.x, sy - plan.active.y, sx - plan.active.x + sw, sy - plan.active.y + sh)
                for sx, sy, sw, sh in box_ignored
            ]
            self.pixel_suppressor.register_boxes(raw_bgr, local_locks, now)
        pixel_ignored = self.pixel_suppressor.locked_rects_screen(plan.active.x, plan.active.y)
        ignored_screen = list(dict.fromkeys(list(box_ignored) + pixel_ignored))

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
            self._flush_empty(now)
            return "empty"

        cleaned_rows: list[str] = []
        used_scores: list[float] = []
        for row in rows:
            joined = " ".join(b.text for b in row)
            cl = clean_line(joined, self.dictionary.glossary, cyr_hint=True)
            if cl and not is_player_ui(cl):
                cleaned_rows.append(cl)
                used_scores.extend(b.score for b in row)

        if not cleaned_rows:
            self.gate.accept(verdict.edges, had_text=False, now=now)
            self._flush_empty(now)
            return "empty"

        text = stitch_wrapped_hyphens("\n".join(cleaned_rows))
        min_conf = min(used_scores) if used_scores else 1.0
        ratio = known_word_ratio(text, self.dictionary.glossary)

        self.gate.accept(verdict.edges, had_text=True, now=now)

        updates = self.stream.feed(text, min_conf, ratio, now)
        if not updates:
            return "held"

        # Only schedule a follow-up confirm pass when OCR is actually uncertain
        # (never waste a 2nd OCR pass on 95%+ confident reads containing proper nouns).
        if ocr_ms > self.SLOW_OCR_CONFIRM_MS:
            need_confirm = (ratio < 0.70) or (min_conf < 0.72)
        else:
            need_confirm = (min_conf < 0.75) or (min_conf < 0.85 and ratio < 0.90) or (ratio < 0.70)
        if need_confirm:
            self._pending_confirm_at = now + self.CONFIRM_DELAY_S

        mode_str = (
            "Manual"
            if plan_after.manual
            else ("Hotspot locked" if plan_after.locked else "Discovering zone…")
        )
        self.status_changed.emit(
            f"{mode_str} · {ocr_ms:.0f} ms · {plan_after.active.w}×{plan_after.active.h}"
        )
        for u in updates:
            # SQLite writes + pymorphy3 lexeme expansion run asynchronously so UI stays instant
            if u.new_dict_words:
                self._enqueue_dict_words(u.new_dict_words)
            if u.action == "dict_only":
                continue
            tokens = self.dictionary.tokenize_for_transcript(u.text)
            log.info(
                "LINE[%s %.0fms conf=%.2f ratio=%.2f] %s",
                u.action,
                ocr_ms,
                min_conf,
                ratio,
                u.text.replace("\n", " / "),
            )
            self.transcript_ready.emit(
                TranscriptEvent(u.action, u.text, tokens, [], ocr_ms)
            )
        return "ocr"

    def _flush_empty(self, now: float) -> None:
        flushed = self.stream.on_empty(now)
        if flushed:
            self._enqueue_dict_words(flushed)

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
