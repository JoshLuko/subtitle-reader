"""Sub-millisecond change gate using Reference Recall (immune to moving video).

Why Reference Recall (`|ref & cur| / |ref|`) instead of symmetric IoU:
  - When a person or camera moves across the empty stage behind a still subtitle,
    symmetric IoU's union (`|ref | cur|`) blows up and triggers wasted OCR passes.
  - Reference Recall only asks whether the previous subtitle's edges are still
    in place, so background motion anywhere outside the letters has zero effect
    on the score—regardless of box width or subtitle alignment—while a changed
    or departed subtitle still drops recall immediately.
  - Rightward growth (`right_edge_col`) still catches rolling captions that keep
    existing letters while appending new words.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np


_DILATE_K = np.ones((3, 3), np.uint8)
_PRESENCE_TILE = 20
_WORK_HEIGHT = 64


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert BGRA or BGR to grayscale with zero unnecessary channel copies."""
    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def edge_features(frame: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute (peak_local_edge_density, dilated_edge_mask) in ONE Canny pass."""
    g = to_gray(frame)
    h, w = g.shape[:2]
    if h < 8 or w < 8:
        return 0.0, np.zeros((1, 1), dtype=bool)

    if h > _WORK_HEIGHT * 3:
        step = max(1, h // (_WORK_HEIGHT * 2))
        g = g[::step, ::step]
        h, w = g.shape[:2]

    scale = 1.0
    if h > _WORK_HEIGHT:
        scale = _WORK_HEIGHT / float(h)
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    canny = cv2.Canny(g, 80, 200)
    edges_u8 = (canny > 0).astype(np.uint8)

    tile = max(3, int(round(_PRESENCE_TILE * scale)))
    if edges_u8.shape[0] < tile or edges_u8.shape[1] < tile:
        presence = float(edges_u8.mean())
    else:
        # uint8 boxFilter scaled by 255 avoids full float32 allocation on ARM
        blurred = cv2.boxFilter(canny, ddepth=cv2.CV_8U, ksize=(tile, tile), normalize=True)
        presence = float(blurred.max()) / 255.0

    dilated = cv2.dilate(edges_u8, _DILATE_K) > 0
    return presence, dilated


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


def edge_recall(ref: np.ndarray, cur: np.ndarray) -> float:
    """Fraction of reference subtitle edges still present in `cur` (background-motion immune)."""
    ref, cur = _align_shape(ref, cur)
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
    inter = float(np.count_nonzero(ref & cur))
    return inter / denom


def edge_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric IoU of two dilated edge masks (used for guard strip burst check)."""
    a, b = _align_shape(a, b)
    inter = float(np.count_nonzero(a & b))
    union = float(np.count_nonzero(a | b))
    if union < 1.0:
        return 1.0
    return inter / union


def span_cols(mask: np.ndarray, bands: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """(leftmost, rightmost) ink column per horizontal band to detect centered/rolling growth."""
    h = mask.shape[0]
    lefts = np.full(bands, -1, dtype=np.int32)
    rights = np.full(bands, -1, dtype=np.int32)
    if mask.size == 0:
        return lefts, rights
    for i in range(bands):
        sub = mask[int(i * h / bands) : int((i + 1) * h / bands)]
        if sub.size == 0:
            continue
        col = sub.sum(axis=0).astype(np.float32)
        peak = float(col.max())
        if peak <= 0:
            continue
        hit = np.flatnonzero(col >= max(2.0, peak * 0.15))
        if hit.size:
            lefts[i] = int(hit[0])
            rights[i] = int(hit[-1])
    return lefts, rights


def right_edge_col(mask: np.ndarray, bands: int = 2) -> np.ndarray:
    """Rightmost ink column per horizontal band to detect rolling-caption growth."""
    return span_cols(mask, bands=bands)[1]


def guard_has_new_text(
    guard_frame: np.ndarray, prev_guard_mask: np.ndarray | None, threshold: float = 0.11
) -> tuple[bool, np.ndarray]:
    """Check whether the upper guard strip suddenly gained text-like edges."""
    presence, mask = edge_features(guard_frame)
    if presence < threshold:
        return False, mask
    if prev_guard_mask is None:
        return True, mask
    sim = edge_iou(prev_guard_mask, mask)
    return sim < 0.78, mask


@dataclass
class GateVerdict:
    should_ocr: bool
    reason: str
    presence: float
    similarity: float
    edges: np.ndarray


class ChangeGate:
    """Cheap temporal gate: fires OCR immediately on real subtitle change."""

    def __init__(
        self,
        presence_threshold: float = 0.13,
        hold_recall: float = 0.84,
        growth_cols: int = 5,
        max_hold_s: float = 1.8,
        empty_refresh_s: float = 1.0,
    ):
        self.presence_threshold = presence_threshold
        self.hold_recall = hold_recall
        self.growth_cols = growth_cols
        self.max_hold_s = max_hold_s
        self.empty_refresh_s = empty_refresh_s

        self._ref_edges: np.ndarray | None = None
        self._ref_left: np.ndarray | None = None
        self._ref_right: np.ndarray | None = None
        self._ref_at: float = 0.0
        self._ref_had_text: bool = False
        self._absent_frames: int = 0

    def reset(self) -> None:
        self._ref_edges = None
        self._ref_left = None
        self._ref_right = None
        self._ref_at = 0.0
        self._ref_had_text = False
        self._absent_frames = 0

    def evaluate(self, frame: np.ndarray, now: float | None = None) -> GateVerdict:
        now = time.monotonic() if now is None else now
        presence, edges = edge_features(frame)
        has_content = presence >= self.presence_threshold

        if not has_content:
            self._absent_frames += 1
            if self._absent_frames >= 2:
                self._ref_edges = None
                self._ref_left = None
                self._ref_right = None
                self._ref_had_text = False
            return GateVerdict(False, "empty", presence, 0.0, edges)

        self._absent_frames = 0

        if self._ref_edges is None:
            return GateVerdict(True, "appeared", presence, 0.0, edges)

        age = now - self._ref_at

        # When the reference frame had NO subtitle (textured video background), one-way
        # recall misses brand-new text painted on top! Use symmetric IoU + fast refresh.
        if not self._ref_had_text:
            iou = edge_iou(self._ref_edges, edges)
            if iou < 0.84:
                return GateVerdict(True, "appeared", presence, iou, edges)
            if age >= self.empty_refresh_s:
                return GateVerdict(True, "refresh", presence, iou, edges)
            return GateVerdict(False, "held", presence, iou, edges)

        rec = edge_recall(self._ref_edges, edges)
        cur_left, cur_right = span_cols(edges, bands=2)
        grew_right = (
            self._ref_right is not None
            and cur_right.shape == self._ref_right.shape
            and int((cur_right - self._ref_right).max()) > self.growth_cols
        )
        # Catch a 1-line subtitle expanding to a 2nd row band
        new_band = (
            self._ref_right is not None
            and any(int(r0) < 0 and int(r1) >= 0 for r0, r1 in zip(self._ref_right, cur_right))
        )
        if grew_right or new_band:
            return GateVerdict(True, "grew", presence, rec, edges)

        if rec < self.hold_recall:
            return GateVerdict(True, "changed", presence, rec, edges)

        if age >= self.max_hold_s:
            return GateVerdict(True, "refresh", presence, rec, edges)

        return GateVerdict(False, "held", presence, rec, edges)

    def accept(self, edges: np.ndarray, had_text: bool, now: float | None = None) -> None:
        self._ref_edges = edges
        self._ref_left, self._ref_right = span_cols(edges, bands=2)
        self._ref_at = time.monotonic() if now is None else now
        self._ref_had_text = had_text
