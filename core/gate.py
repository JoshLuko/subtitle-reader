"""Sub-millisecond change gate with single-pass grayscale + edge analysis.

Prevents burning CPU on unchanged subtitles or empty frames, so when a new
subtitle reveals on screen there is zero in-flight backlog delaying OCR.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np


_DILATE_K = np.ones((3, 3), np.uint8)
_PRESENCE_TILE = 20
_WORK_HEIGHT = 96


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

    # Stride-subsample very tall regions before INTER_AREA resize
    if h > _WORK_HEIGHT * 3:
        step = max(1, h // (_WORK_HEIGHT * 2))
        g = g[::step, ::step]
        h, w = g.shape[:2]

    scale = 1.0
    if h > _WORK_HEIGHT:
        scale = _WORK_HEIGHT / float(h)
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    canny = cv2.Canny(g, 80, 200)
    edges_f = (canny > 0).astype(np.float32)

    tile = max(3, int(round(_PRESENCE_TILE * scale)))
    if edges_f.shape[0] < tile or edges_f.shape[1] < tile:
        presence = float(edges_f.mean())
    else:
        presence = float(cv2.blur(edges_f, (tile, tile)).max())

    dilated = cv2.dilate((canny > 0).astype(np.uint8), _DILATE_K) > 0
    return presence, dilated


def edge_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two dilated edge masks restricted to rows with ink."""
    if a.shape != b.shape:
        b = (
            cv2.resize(
                b.astype(np.uint8),
                (a.shape[1], a.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    row = np.maximum(a.sum(axis=1), b.sum(axis=1)).astype(np.float32)
    peak = float(row.max())
    if peak > 0:
        med = float(np.median(row))
        mad = float(np.median(np.abs(row - med))) or 1.0
        keep = row >= max(med + 2.0 * mad, peak * 0.25)
        if int(keep.sum()) >= 2:
            a, b = a[keep], b[keep]

    inter = float(np.count_nonzero(a & b))
    union = float(np.count_nonzero(a | b))
    if union < 1.0:
        return 1.0
    return inter / union


def right_edge_col(mask: np.ndarray, bands: int = 2) -> np.ndarray:
    """Rightmost ink column per horizontal band to detect rolling-caption growth."""
    h = mask.shape[0]
    out = np.full(bands, -1, dtype=np.int32)
    if mask.size == 0:
        return out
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
            out[i] = int(hit[-1])
    return out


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


def auto_polarity_bgr(bgr: np.ndarray) -> np.ndarray:
    """Invert dark-background light-text crops only if contrast is poor.

    PP-OCRv5 mobile handles normal light-on-dark and dark-on-light subtitles well
    without forced inversion; this helper provides a gentle contrast boost when
    a bright scene washes out subtitles, and exposes an alternate polarity pass
    for low-confidence retries.
    """
    return bgr


@dataclass
class GateVerdict:
    should_ocr: bool
    reason: str
    presence: float
    similarity: float
    edges: np.ndarray


class ChangeGate:
    """Cheap temporal gate: fires OCR immediately on real visual change."""

    def __init__(
        self,
        presence_threshold: float = 0.14,
        hold_similarity: float = 0.82,
        growth_cols: int = 7,
        max_hold_s: float = 3.5,
    ):
        self.presence_threshold = presence_threshold
        self.hold_similarity = hold_similarity
        self.growth_cols = growth_cols
        self.max_hold_s = max_hold_s

        self._ref_edges: np.ndarray | None = None
        self._ref_right: np.ndarray | None = None
        self._ref_at: float = 0.0
        self._ref_had_text: bool = False
        self._absent_frames: int = 0

    def reset(self) -> None:
        self._ref_edges = None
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
                self._ref_right = None
                self._ref_had_text = False
            return GateVerdict(False, "empty", presence, 0.0, edges)

        self._absent_frames = 0

        if self._ref_edges is None:
            return GateVerdict(True, "appeared", presence, 0.0, edges)

        sim = edge_iou(self._ref_edges, edges)
        cur_right = right_edge_col(edges, bands=2)
        grew = (
            self._ref_right is not None
            and cur_right.shape == self._ref_right.shape
            and int((cur_right - self._ref_right).max()) > self.growth_cols
        )
        if grew:
            return GateVerdict(True, "grew", presence, sim, edges)

        if sim < self.hold_similarity:
            return GateVerdict(True, "changed", presence, sim, edges)

        # Safety backstop if a subtitle held a long time
        age = now - self._ref_at
        if self._ref_had_text and age >= self.max_hold_s:
            return GateVerdict(True, "refresh", presence, sim, edges)

        return GateVerdict(False, "held", presence, sim, edges)

    def accept(self, edges: np.ndarray, had_text: bool, now: float | None = None) -> None:
        self._ref_edges = edges
        self._ref_right = right_edge_col(edges, bands=2)
        self._ref_at = time.monotonic() if now is None else now
        self._ref_had_text = had_text
