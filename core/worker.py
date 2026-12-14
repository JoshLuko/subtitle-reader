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

import cv2
import numpy as np
from PyQt5.QtCore import QMutex, QMutexLocker, QThread, pyqtSignal

from .capture import Rect, ScreenCapture
from .dictionary import PersonalDictionary, WordToken
from .gate import ChangeGate, _peak_tile_density
from .ocr import OcrEngine
from .region import RegionManager
from .rules import (
    clean_line,
    fold_twins,
    line_key,
    has_cyrillic,
    is_player_ui,
    known_word_ratio,
    stitch_wrapped_hyphens,
)
from .static import OcrBox, StaticFilter, SubtitleProfile
from .stream import SubtitleStream
from .zh.rules import (
    clean_zh_line,
    has_cjk,
    is_zh_player_ui,
    known_zh_word_ratio,
    looks_like_zh_subtitle,
)


log = logging.getLogger("russian_v3")
diag_log = logging.getLogger("russian_v3.diag")
if not diag_log.handlers:
    diag_log.addHandler(logging.NullHandler())
_SETTLE_SLACK_K = np.ones((3, 3), np.uint8)


_CYR_LOOKALIKE = frozenset("ABCEHKMOPTXacepoxyëёmkbrun")  # m=м k=к b=ь r=г u=и n=п


def _cyrillic_lookalike(text: str) -> bool:
    """True if every letter is a Latin homoglyph of a Cyrillic letter (Hy, Bcë, cmex)."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and all(c in _CYR_LOOKALIKE for c in letters)


@dataclass(slots=True)
class DiagEvent:
    lang: str
    outcome: str                # "new" | "replace" | "held" | "rejected" | "blank"
    ocr_ms: float
    tgt_chars: int
    lat_chars: int
    rej_chars: int
    started_mono: float
    finished_mono: float
    mode_h: float | None
    kept_preview: str
    rej_details: tuple[str, ...] = ()   # "text (NNpx): reason" per rejected box (tooltip)
    style_state: str = ""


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


class PipelineWorker(QThread):
    transcript_ready = pyqtSignal(object)   # TranscriptEvent
    dict_changed = pyqtSignal(list)         # lemmas flushed on silence/empty
    area_changed = pyqtSignal(object)       # AreaSnapshot
    status_changed = pyqtSignal(str)
    diag_ready = pyqtSignal(object)         # DiagEvent

    CADENCE_MS = 50                         # 20 Hz cheap poll on mss -> <=25ms avg reveal wait
    WAYLAND_EMPTY_SLEEP_MS = 90             # Calm idle wait when no subtitles are visible
    WAYLAND_HELD_SLEEP_MS = 50              # Responsive wake when a steady subtitle changes
    WAYLAND_ACTIVE_CADENCE_MS = 0           # Zero artificial delay while subtitles are actively streaming
    SLOW_OCR_CONFIRM_MS = 450.0             # Skip marginal confirm re-reads on slow Pi frames
    CONFIRM_DELAY_S = 0.18                  # Fast cleanup pass for initial messy frames
    GROWTH_COALESCE_S = 0.24                # Batch rapid rolling-caption word appends into 1 read
    SETTLE_FRAMES = 3                       # Checks text-like strokes must hold still before a re-read

    def __init__(
        self,
        region_mgr: RegionManager,
        dictionary: PersonalDictionary,
        engine: OcrEngine | None = None,
        lang: str = "ru",
        parent=None,
    ):
        super().__init__(parent)
        self.lang = lang
        self.region_mgr = region_mgr
        self.dictionary = dictionary
        self.engine = engine or OcrEngine(lang=lang)
        self.capture = ScreenCapture()
        self._build_ocr_state()

        self._mutex = QMutex()
        self._running = False
        self._paused = False
        self._pending_confirm_at = 0.0
        self._last_area_sig: tuple | None = None
        self._last_read_end_mono: float | None = None
        self._dict_q: queue.Queue[str | None] = queue.Queue()
        self._dict_thread: threading.Thread | None = None
        self._last_fed_key = ""
        self._reset_settle()

    # -- settle re-read ------------------------------------------------------
    # After a read finds no subtitle, the gate sleeps until strokes appear outside what
    # that frame showed. A subtitle that lands inside those strokes (a short line replacing
    # a longer one, a line uncovered after a seek/overlay frame read empty) never wakes it.
    # So when text-like strokes hold still for SETTLE_FRAMES checks, read once more.
    # Only strokes present in every one of those checks count, so a moving background
    # (audience, panning scene) drops out. One extra read per empty read the gate
    # triggered: the extra read's own empty result never arms another.
    def _reset_settle(self) -> None:
        self._settle_armed = False
        self._settle_hist: list[np.ndarray] = []
        self._retry_pending = False

    def _arm_settle(self) -> None:
        self._settle_armed = True
        self._settle_hist = []

    def _settle_due(self, verdict) -> bool:
        if not self._settle_armed:
            return False
        strokes = verdict.strokes
        if (
            verdict.reason != "empty"
            or strokes is None
            or verdict.presence < self.gate.presence_threshold
        ):
            # No text-like strokes left on screen: nothing to re-read
            self._reset_settle()
            return False
        if self._settle_hist and self._settle_hist[-1].shape != strokes.shape:
            self._settle_hist = []
        self._settle_hist.append(strokes)
        if len(self._settle_hist) > self.SETTLE_FRAMES:
            self._settle_hist.pop(0)
        if len(self._settle_hist) < self.SETTLE_FRAMES:
            return False
        # Strokes that stayed in place (1 px slack) through every check
        core = strokes.copy()
        for prev in self._settle_hist[:-1]:
            core &= cv2.dilate(prev.astype(np.uint8), _SETTLE_SLACK_K) > 0
        if _peak_tile_density(core.astype(np.uint8) * 255) < self.gate.presence_threshold:
            return False
        self._settle_armed = False  # the one extra read for this empty read
        self._settle_hist = []
        return True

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

    def _build_ocr_state(self) -> None:
        """Fresh OCR pipeline state, exactly as at program start."""
        self.gate = ChangeGate()
        real_sub_fn = (
            (lambda t, g=self.dictionary.glossary: looks_like_zh_subtitle(t, g))
            if self.lang == "zh"
            else None
        )
        self.static_filter = StaticFilter(is_real_subtitle=real_sub_fn)
        self.profile = SubtitleProfile(is_real_subtitle=real_sub_fn)
        self.stream = SubtitleStream(self.dictionary.glossary, lang=self.lang)

    def soft_reset(self) -> None:
        """Return the OCR pipeline to its just-launched state (models stay loaded)."""
        with QMutexLocker(self._mutex):
            self._build_ocr_state()
            self.engine.reset_cache()
            self._reset_settle()
            self._last_fed_key = ""

    def clear_stream(self) -> None:
        with QMutexLocker(self._mutex):
            self.stream.reset()
            self.gate.reset()
            self.engine.reset_cache()
            self._reset_settle()
            self._last_fed_key = ""
            self.static_filter.reset()
            self.profile.reset()

    def set_manual_rect(self, rect: Rect) -> Rect:
        with QMutexLocker(self._mutex):
            prev = self.region_mgr.current_rect
            r = self.region_mgr.set_manual(rect)
            self.gate.reset()
            self.engine.reset_cache()
            self._reset_settle()
            self.capture.cancel_prefetch()
            if (r.w, r.h) != (prev.w, prev.h):
                self.profile.reset()
            return r

    def nudge_rect(self, dx: int, dy: int) -> Rect:
        with QMutexLocker(self._mutex):
            r = self.region_mgr.nudge(dx, dy)
            self.gate.reset()
            self.engine.reset_cache()
            self._reset_settle()
            self.capture.cancel_prefetch()
            return r

    # -- main loop -----------------------------------------------------------
    def run(self) -> None:
        self._running = True
        self._start_dict_writer()
        self.status_changed.emit(
            "Loading PP-OCRv5 Chinese & CC-CEDICT…"
            if self.lang == "zh"
            else "Loading PP-OCRv5 eslav & Russian glossary…"
        )
        try:
            self.dictionary.glossary.ensure()
            self.engine.load()
        except Exception as exc:  # noqa: BLE001
            log.exception("Engine startup failed")
            self.status_changed.emit(f"Startup error: {exc}")
            self._stop_dict_writer()
            return

        r0 = self.region_mgr.current_rect
        self.status_changed.emit(f"Ready ({self.engine.backend_name}) · {r0.w}×{r0.h}")
        log.info("Worker started (%s, lang=%s)", self.engine.backend_name, self.lang)

        while self._running:
            t0 = time.perf_counter()
            if self._paused:
                self.capture.cancel_prefetch()
                QThread.msleep(150 if self.capture.uses_grim_subprocess else self.CADENCE_MS)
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
        if self.capture.uses_grim_subprocess:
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
            crop_rect = self.region_mgr.current_rect

        crop_raw = self.capture.grab(crop_rect)
        verdict = self.gate.evaluate(crop_raw, now)

        # Check if a fade-in confirm retry is due
        confirm_due = bool(self._pending_confirm_at and now >= self._pending_confirm_at)
        retry_due = (not verdict.should_ocr) and (not confirm_due) and self._settle_due(verdict)
        self._retry_pending = retry_due
        if retry_due:
            diag_log.info("SETTLE re-read: screen held still after a read with no subtitle")
        if not verdict.should_ocr and not confirm_due and not retry_due:
            if verdict.reason == "empty":
                self._flush_empty(now)
            self._publish_area(crop_rect)
            return verdict.reason

        # Batch rapid word-by-word rolling growth (~240ms floor) while firing at 0ms on fresh lines!
        if (
            not confirm_due
            and verdict.reason == "grew"
            and self._last_read_end_mono is not None
            and (now - self._last_read_end_mono) < self.GROWTH_COALESCE_S
        ):
            self._publish_area(crop_rect)
            return "held"

        if confirm_due:
            self._pending_confirm_at = 0.0

        started_mono = time.monotonic()
        t_ocr = time.perf_counter()
        bgr = self.capture.to_bgr(crop_raw)
        frame_hw = (bgr.shape[0], bgr.shape[1])
        self.capture.prefetch(crop_rect)
        boxes = self.engine.read(bgr)
        ocr_ms = (time.perf_counter() - t_ocr) * 1000.0
        for b in boxes:
            b.reject_reason = ""

        # 1. Text-identity static watermark filter (never blinds screen coordinates/pixels)
        kept = self.static_filter.filter(boxes, crop_rect.x, crop_rect.y, now)
        # 2. Caption-style gate (stroke + text colour) & glyph-baseline tilt (drops graphics, rotated text)
        kept = self.profile.filter(kept)

        # Group into top-to-bottom, left-to-right subtitle rows
        rows, _ = self._group_rows(kept, target_fn=has_cjk if self.lang == "zh" else has_cyrillic)
        if self.lang == "zh":
            rows = [r for r in (self._drop_stray_singles(r) for r in rows) if r]
        script = "Chinese" if self.lang == "zh" else "Cyrillic"
        in_rows = {id(b) for r in rows for b in r}
        for b in kept:
            if id(b) not in in_rows and not b.reject_reason:
                b.reject_reason = (
                    f"not {script}, outside the subtitle row"
                    if rows
                    else f"no {script} line on screen to anchor to"
                )
        self._publish_area(crop_rect)

        if not rows:
            self._emit_diag(
                outcome="rejected" if boxes else "blank",
                ocr_ms=ocr_ms,
                started_mono=started_mono,
                cleaned_rows=(),
                surviving_ids=set(),
                all_boxes=boxes,
                min_conf=0.0,
                ratio=0.0,
            )
            self.gate.accept(
                verdict.edges,
                had_text=False,
                now=now,
                strokes=verdict.strokes,
                frame_shape=frame_hw,
            )
            if not self._retry_pending:
                self._arm_settle()
            self._retry_pending = False
            self._flush_empty(now)
            return "empty"

        cleaned_rows: list[str] = []
        row_char_confs: list[list[float]] = []
        used_scores: list[float] = []
        surviving_ids: set[int] = set()
        surviving_rects: list[tuple[float, float, float, float]] = []

        def _row_nonspace_confs(r_boxes: list[OcrBox]) -> list[float]:
            out_c: list[float] = []
            for b in r_boxes:
                if b.char_confs and len(b.char_confs) == len(b.text):
                    out_c.extend(float(c) for ch, c in zip(b.text, b.char_confs) if not ch.isspace())
                else:
                    out_c.extend(float(b.score) for ch in b.text if not ch.isspace())
            return out_c

        for row in rows:
            if self.lang == "zh":
                parts: list[str] = []
                for b in row:
                    t = b.text.strip()
                    if not t:
                        continue
                    if parts and not (
                        ("\u4e00" <= parts[-1][-1] <= "\u9fff")
                        or ("\u4e00" <= t[0] <= "\u9fff")
                    ):
                        parts.append(" " + t)
                    else:
                        parts.append(t)
                cl = clean_zh_line("".join(parts))
                if cl and not is_player_ui(cl) and not is_zh_player_ui(cl):
                    cleaned_rows.append(cl)
                    row_char_confs.append(_row_nonspace_confs(row))
                    used_scores.extend(b.score for b in row)
                    surviving_ids.update(id(b) for b in row)
                    surviving_rects.extend((b.x0, b.y0, b.x1, b.y1) for b in row)
                else:
                    why = "player UI text" if cl else "nothing left after cleanup"
                    for b in row:
                        b.reject_reason = why
            else:
                joined = " ".join(b.text for b in row)
                cl = clean_line(joined, self.dictionary.glossary, cyr_hint=True)
                if cl and not is_player_ui(cl):
                    cleaned_rows.append(cl)
                    row_char_confs.append(_row_nonspace_confs(row))
                    used_scores.extend(b.score for b in row)
                    surviving_ids.update(id(b) for b in row)
                    surviving_rects.extend((b.x0, b.y0, b.x1, b.y1) for b in row)
                else:
                    why = "player UI text" if cl else "nothing left after cleanup"
                    for b in row:
                        b.reject_reason = why

        if not cleaned_rows:
            self._emit_diag(
                outcome="rejected" if boxes else "blank",
                ocr_ms=ocr_ms,
                started_mono=started_mono,
                cleaned_rows=(),
                surviving_ids=set(),
                all_boxes=boxes,
                min_conf=0.0,
                ratio=0.0,
            )
            self.gate.accept(
                verdict.edges,
                had_text=False,
                now=now,
                strokes=verdict.strokes,
                frame_shape=frame_hw,
            )
            if not self._retry_pending:
                self._arm_settle()
            self._retry_pending = False
            self._flush_empty(now)
            return "empty"

        text = "\n".join(cleaned_rows) if self.lang == "zh" else stitch_wrapped_hyphens("\n".join(cleaned_rows))
        min_conf = min(used_scores) if used_scores else 1.0
        ratio = (
            known_zh_word_ratio(text, self.dictionary.glossary)
            if self.lang == "zh"
            else known_word_ratio(text, self.dictionary.glossary)
        )

        self.gate.accept(
            verdict.edges,
            had_text=True,
            now=now,
            strokes=verdict.strokes,
            text_rects=surviving_rects,
            frame_shape=frame_hw,
        )

        was_retry = self._retry_pending
        self._reset_settle()
        fed_key = fold_twins(line_key(text))
        if was_retry and StaticFilter._keys_match(fed_key, self._last_fed_key):
            # The re-read found the line already in the transcript (the empty read was a
            # passing overlay/seek frame): don't add it again.
            self._emit_diag(
                outcome="held",
                ocr_ms=ocr_ms,
                started_mono=started_mono,
                cleaned_rows=cleaned_rows,
                surviving_ids=surviving_ids,
                all_boxes=boxes,
                min_conf=min_conf,
                ratio=ratio,
            )
            return "held"
        self._last_fed_key = fed_key

        updates = self.stream.feed(text, min_conf, ratio, now, row_char_confs=row_char_confs)
        ui_actions = [u.action for u in updates if u.action != "dict_only"]
        if not updates:
            self._emit_diag(
                outcome="held",
                ocr_ms=ocr_ms,
                started_mono=started_mono,
                cleaned_rows=cleaned_rows,
                surviving_ids=surviving_ids,
                all_boxes=boxes,
                min_conf=min_conf,
                ratio=ratio,
            )
            return "held"

        self._emit_diag(
            outcome=ui_actions[-1] if ui_actions else "held",
            ocr_ms=ocr_ms,
            started_mono=started_mono,
            cleaned_rows=cleaned_rows,
            surviving_ids=surviving_ids,
            all_boxes=boxes,
            min_conf=min_conf,
            ratio=ratio,
        )

        # Only schedule a follow-up confirm pass when OCR is actually uncertain
        # (never waste a 2nd OCR pass on 95%+ confident reads containing proper nouns).
        if ocr_ms > self.SLOW_OCR_CONFIRM_MS:
            need_confirm = (ratio < 0.70) or (min_conf < 0.72)
        else:
            need_confirm = (min_conf < 0.75) or (min_conf < 0.85 and ratio < 0.90) or (ratio < 0.70)
        if need_confirm:
            self._pending_confirm_at = now + self.CONFIRM_DELAY_S

        lang_badge = "ZH" if self.lang == "zh" else "RU"
        mh = self.profile.mode_height
        h_str = f" · h≈{mh:.0f}px" if mh is not None else ""
        self.status_changed.emit(f"{lang_badge} · {ocr_ms:.0f} ms · {crop_rect.w}×{crop_rect.h}{h_str}")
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

    def _emit_diag(
        self,
        outcome: str,
        ocr_ms: float,
        started_mono: float,
        cleaned_rows,
        surviving_ids: set[int],
        all_boxes: list[OcrBox],
        min_conf: float,
        ratio: float,
    ) -> None:
        finished_mono = time.monotonic()
        wait_s = (
            max(0.0, started_mono - self._last_read_end_mono)
            if self._last_read_end_mono is not None
            else 0.0
        )
        self._last_read_end_mono = finished_mono

        joined_kept = " / ".join(cleaned_rows) if cleaned_rows else ""
        if self.lang == "zh":
            tgt_chars = sum(1 for c in joined_kept if "\u4e00" <= c <= "\u9fff")
        else:
            tgt_chars = sum(1 for c in joined_kept if "\u0400" <= c <= "\u04ff")
        lat_chars = sum(1 for c in joined_kept if ("A" <= c <= "Z") or ("a" <= c <= "z"))

        rej_boxes = [b for b in all_boxes if id(b) not in surviving_ids]
        rej_chars = sum(sum(1 for c in b.text if not c.isspace()) for b in rej_boxes)
        rej_preview = " | ".join(
            f"{b.text}({b.effective_h:.0f}px)" for b in rej_boxes[:6]
        )
        rej_details = tuple(
            f"{b.text} ({b.effective_h:.0f}px): {b.reject_reason or 'unclassified'}"
            for b in rej_boxes[:8]
        )
        mh = self.profile.mode_height

        diag_log.info(
            "READ lang=%s out=%s ms=%.0f wait_s=%.2f tgt=%d lat=%d rej=%d mode_h=%s conf=%.2f ratio=%.2f kept=%r rej_boxes=%r reasons=%r",
            self.lang,
            outcome,
            ocr_ms,
            wait_s,
            tgt_chars,
            lat_chars,
            rej_chars,
            f"{mh:.1f}" if mh is not None else "none",
            min_conf,
            ratio,
            joined_kept[:120],
            rej_preview[:120],
            " | ".join(rej_details),
        )
        for line in self.profile.last_style_report:
            diag_log.info("%s", line)
        self.profile.last_style_report = []
        self.diag_ready.emit(
            DiagEvent(
                lang=self.lang,
                outcome=outcome,
                ocr_ms=ocr_ms,
                tgt_chars=tgt_chars,
                lat_chars=lat_chars,
                rej_chars=rej_chars,
                started_mono=started_mono,
                finished_mono=finished_mono,
                mode_h=mh,
                kept_preview=joined_kept[:160],
                rej_details=rej_details,
                style_state=self.profile.state_text() if rej_boxes else "",
            )
        )

    def _flush_empty(self, now: float) -> None:
        flushed = self.stream.on_empty(now)
        if flushed:
            self._enqueue_dict_words(flushed)

    @staticmethod
    def _group_rows(
        boxes: list[OcrBox],
        target_fn=has_cyrillic,
    ) -> tuple[list[list[OcrBox]], list[tuple[float, float, float, float]]]:
        """Group detected boxes into reading-order rows anchored on target-script content."""
        # Anchor on target-script boxes; in Russian mode also on boxes made only of
        # Latin look-alikes of Cyrillic letters (OCR reading Ну as Hy, Всё as Bcë).
        cyr = [
            b
            for b in boxes
            if target_fn(b.text)
            or (target_fn is has_cyrillic and _cyrillic_lookalike(b.text))
        ]
        if not cyr:
            return [], []

        top = min(b.y0 for b in cyr)
        bot = max(b.y1 for b in cyr)
        med_h = float(np.median([b.height for b in cyr]))

        # Keep non-target boxes (inline English names, numbers, >>, whole Latin caption
        # lines) that already passed the caption-style gate, when they sit inside the
        # subtitle band (within one line above/below) and horizontally within reach of
        # the target-script text — never distant browser sidebars!
        max_h_gap = max(36.0, med_h * 3.0)
        span_x0 = min(c.x0 for c in cyr) - max_h_gap
        span_x1 = max(c.x1 for c in cyr) + max_h_gap
        keep = [
            b
            for b in boxes
            if target_fn(b.text)
            or (
                b.y1 >= top - med_h
                and b.y0 <= bot + med_h
                and b.x1 >= span_x0
                and b.x0 <= span_x1
            )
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

    @staticmethod
    def _drop_stray_singles(row: list[OcrBox]) -> list[OcrBox]:
        """Drop 1-character boxes standing apart from the rest of a row (stripes or
        edges read as 一/二/小, a lone digit) so they aren't glued onto the line."""
        if len(row) < 2:
            return row
        h = float(np.median([b.height for b in row]))
        keep: list[OcrBox] = []
        for b in row:
            if sum(1 for c in b.text if c.isalnum()) == 1:
                gap = min(max(o.x0 - b.x1, b.x0 - o.x1) for o in row if o is not b)
                if gap > h:
                    b.reject_reason = "stray single character apart from the line"
                    continue
            keep.append(b)
        return keep or row

    def _publish_area(self, active: Rect) -> None:
        sig = active.as_tuple()
        if sig != self._last_area_sig:
            self._last_area_sig = sig
            self.area_changed.emit(AreaSnapshot(active))
