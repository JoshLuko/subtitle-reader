"""Sub-millisecond change gate using Paired-Stroke Text Energy + Box-Masked Recall.

How this eliminates wasted `blank` and grey `held` OCR passes:
  1. Paired Horizontal Stroke Energy (`|dx > +T|` & `|dx < -T|` within ~4px):
     Single scene edges (walls, faces, letterbox borders, camera pans) have only
     one gradient polarity and score ~0.00, whereas rendered subtitle glyphs
     (white-on-dark, outlined, or black-on-white like Demolition Man) have dense
     opposite-polarity vertical strokes and score 0.40–1.00.
  2. Tight Box-Masked Reference Recall:
     Once OCR finds subtitle boxes `[(x0, y0, x1, y1), ...]`, `edge_recall` is
     evaluated ONLY inside those exact box coordinates. Even inside an 1800px-wide
     capture zone, 1600px of moving video beside a short 2-char subtitle ('我爸' / 'Да')
     has zero effect on recall.
  3. Outside-Box Stroke Trigger & Empty-Frame Stroke Memory:
     While a subtitle is held, OCR wakes up ONLY if (a) the subtitle boxes' own
     edges drop below `hold_recall`, or (b) fresh paired-stroke text appears
     outside the held boxes (rolling growth / 2nd line). When an OCR pass yields
     no valid subtitle (`had_text=False`), its static background strokes are
     remembered so they never trigger back-to-back `blank`/`rejected` passes.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np


_DILATE_3 = np.ones((3, 3), np.uint8)
_STROKE_PAIR_K = np.ones((1, 13), np.uint8)
_BOX_MARGIN_K = np.ones((5, 9), np.uint8)
_EMPTY_SWAY_K = np.ones((13, 27), np.uint8)
_WORK_HEIGHT = 64
_STROKE_GRAD_THR = 95
_TILE_PX = 14


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert BGRA or BGR to grayscale with zero unnecessary channel copies."""
    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _downsample_gray(frame: np.ndarray) -> np.ndarray:
    g = to_gray(frame)
    h, w = g.shape[:2]
    if h > _WORK_HEIGHT * 2:
        step = max(1, h // (_WORK_HEIGHT * 2))
        g = g[::step, ::step]
        h, w = g.shape[:2]
    if h > _WORK_HEIGHT:
        scale = _WORK_HEIGHT / float(h)
        g = cv2.resize(g, (max(8, int(round(w * scale))), _WORK_HEIGHT), interpolation=cv2.INTER_AREA)
    return g


def _peak_tile_density(mask_u8: np.ndarray, tile: int = _TILE_PX) -> float:
    h, w = mask_u8.shape[:2]
    if h == 0 or w == 0:
        return 0.0
    th = min(h, max(3, tile))
    tw = min(w, max(3, tile))
    blurred = cv2.boxFilter(mask_u8, ddepth=cv2.CV_8U, ksize=(tw, th), normalize=True)
    return float(blurred.max()) / 255.0


def edge_features(frame: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute (stroke_presence, dilated_canny_edges, paired_stroke_mask) in <0.8ms."""
    g = _downsample_gray(frame)
    h, w = g.shape[:2]
    if h < 8 or w < 8:
        empty = np.zeros((1, 1), dtype=bool)
        return 0.0, empty, empty

    # 1. Paired opposite-polarity horizontal gradients (isolates glyph strokes from scene edges)
    gx = cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)
    pos = (gx > _STROKE_GRAD_THR).astype(np.uint8)
    neg = (gx < -_STROKE_GRAD_THR).astype(np.uint8)
    paired_u8 = (cv2.dilate(pos, _STROKE_PAIR_K) & cv2.dilate(neg, _STROKE_PAIR_K)) * 255
    presence = _peak_tile_density(paired_u8, _TILE_PX)

    # 2. Dilated Canny edges for crisp glyph-retention recall inside known text boxes
    canny = cv2.Canny(g, 80, 200)
    dilated_edges = cv2.dilate((canny > 0).astype(np.uint8), _DILATE_3) > 0
    return presence, dilated_edges, (paired_u8 > 0)


def _align_shape(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if a.shape != b.shape:
        b = (
            cv2.resize(
                b.astype(np.uint8),
                (a.shape[1], a.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    return a, b


def edge_recall(
    ref: np.ndarray, cur: np.ndarray, roi_mask: np.ndarray | None = None
) -> float:
    """Fraction of reference subtitle edges still present in `cur`."""
    ref, cur = _align_shape(ref, cur)
    if roi_mask is not None and roi_mask.shape == ref.shape and np.any(roi_mask):
        ref_m = ref & roi_mask
        cur_m = cur & roi_mask
        denom = float(np.count_nonzero(ref_m))
        if denom >= 1.0:
            return float(np.count_nonzero(ref_m & cur_m)) / denom

    ref_rows = ref.sum(axis=1).astype(np.float32)
    peak = float(ref_rows.max())
    if peak > 0:
        med = float(np.median(ref_rows))
        mad = float(np.median(np.abs(ref_rows - med))) or 1.0
        keep = ref_rows >= max(med + 2.0 * mad, peak * 0.25)
        if int(keep.sum()) >= 2:
            ref, cur = ref[keep], cur[keep]

    denom = float(np.count_nonzero(ref))
    if denom < 1.0:
        return 1.0 if np.count_nonzero(cur) < 1.0 else 0.0
    return float(np.count_nonzero(ref & cur)) / denom


@dataclass
class GateVerdict:
    should_ocr: bool
    reason: str
    presence: float
    similarity: float
    edges: np.ndarray
    strokes: np.ndarray | None = None


class ChangeGate:
    """Temporal gate: wakes OCR only on real glyph appearance, growth, or departure."""

    def __init__(
        self,
        presence_threshold: float = 0.18,
        hold_recall: float = 0.80,
    ):
        self.presence_threshold = presence_threshold
        self.hold_recall = hold_recall

        self._ref_edges: np.ndarray | None = None
        self._ref_strokes: np.ndarray | None = None
        self._ref_box_mask: np.ndarray | None = None
        self._ref_outside_excl: np.ndarray | None = None
        self._ref_had_text: bool = False
        self._absent_frames: int = 0

    def reset(self) -> None:
        self._ref_edges = None
        self._ref_strokes = None
        self._ref_box_mask = None
        self._ref_outside_excl = None
        self._ref_had_text = False
        self._absent_frames = 0

    def evaluate(self, frame: np.ndarray, now: float | None = None) -> GateVerdict:
        _ = time.monotonic() if now is None else now
        presence, edges, strokes = edge_features(frame)
        has_strokes = presence >= self.presence_threshold

        if not has_strokes:
            self._absent_frames += 1
            if self._absent_frames >= 2:
                self.reset()
            return GateVerdict(False, "empty", presence, 0.0, edges, strokes)

        self._absent_frames = 0

        if self._ref_edges is None:
            return GateVerdict(True, "appeared", presence, 0.0, edges, strokes)

        # Previous OCR pass found NO valid subtitle (e.g. rejected chart or background texture):
        # stay asleep unless genuinely NEW paired text strokes appear elsewhere in the frame!
        if not self._ref_had_text:
            if self._ref_strokes is None or self._ref_strokes.shape != strokes.shape:
                return GateVerdict(True, "appeared", presence, 0.0, edges, strokes)
            prev_dil = cv2.dilate(self._ref_strokes.astype(np.uint8), _EMPTY_SWAY_K) > 0
            novel_u8 = (strokes & ~prev_dil).astype(np.uint8) * 255
            novel_pres = _peak_tile_density(novel_u8, _TILE_PX)
            if novel_pres >= self.presence_threshold:
                return GateVerdict(True, "appeared", novel_pres, 0.0, edges, strokes)
            # Track slowly swaying non-subtitle graphics (e.g. printed shirt) without waking OCR
            self._ref_strokes = strokes
            return GateVerdict(False, "empty", presence, 1.0, edges, strokes)

        # Previous OCR pass HAD valid subtitle text:
        # 1) Check whether the known subtitle boxes' own glyph edges are still intact
        rec = edge_recall(self._ref_edges, edges, roi_mask=self._ref_box_mask)
        if rec < self.hold_recall:
            return GateVerdict(True, "changed", presence, rec, edges, strokes)

        # 2) Check whether new glyph strokes appeared OUTSIDE the held subtitle boxes
        #    (rolling YouTube words appending rightward or a 2nd line appearing)
        if self._ref_outside_excl is not None and self._ref_outside_excl.shape == strokes.shape:
            outside_u8 = (strokes & ~self._ref_outside_excl).astype(np.uint8) * 255
            outside_pres = _peak_tile_density(outside_u8, _TILE_PX)
            if outside_pres >= self.presence_threshold:
                return GateVerdict(True, "grew", outside_pres, rec, edges, strokes)

        return GateVerdict(False, "held", presence, rec, edges, strokes)

    def accept(
        self,
        edges: np.ndarray,
        had_text: bool,
        now: float | None = None,
        strokes: np.ndarray | None = None,
        text_rects: list[tuple[float, float, float, float]] | None = None,
        frame_shape: tuple[int, int] | None = None,
    ) -> None:
        _ = now
        self._ref_edges = edges
        self._ref_strokes = strokes
        self._ref_had_text = had_text
        self._ref_box_mask = None
        self._ref_outside_excl = None

        eh, ew = edges.shape[:2]
        if had_text and text_rects and frame_shape and frame_shape[0] > 0 and frame_shape[1] > 0:
            fh, fw = frame_shape
            sx = ew / float(fw)
            sy = eh / float(fh)
            mask = np.zeros((eh, ew), dtype=np.uint8)
            for x0, y0, x1, y1 in text_rects:
                ix0 = max(0, int(round(x0 * sx)) - 2)
                iy0 = max(0, int(round(y0 * sy)) - 2)
                ix1 = min(ew, int(round(x1 * sx)) + 2)
                iy1 = min(eh, int(round(y1 * sy)) + 2)
                if ix1 > ix0 and iy1 > iy0:
                    mask[iy0:iy1, ix0:ix1] = 1
            if np.any(mask):
                self._ref_box_mask = mask > 0
                excl = cv2.dilate(mask, _BOX_MARGIN_K) > 0
                # Also exclude any already-present non-subtitle strokes (e.g. static chart)
                if strokes is not None and strokes.shape == (eh, ew):
                    bg_strokes = cv2.dilate((strokes & ~self._ref_box_mask).astype(np.uint8), _DILATE_3) > 0
                    excl = excl | bg_strokes
                self._ref_outside_excl = excl
        elif had_text and strokes is not None and strokes.shape == (eh, ew):
            self._ref_outside_excl = cv2.dilate(strokes.astype(np.uint8), _BOX_MARGIN_K) > 0
