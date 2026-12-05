"""Surgical OpenCV pixel-level static logo suppressor (text-guided).

Unlike whole-frame background subtraction (which can over-flag static video
backgrounds like desks, slides, or motherboards), this suppressor ONLY activates
on tight bounding boxes already confirmed as static text logos by `StaticFilter`.

Inside each confirmed logo box:
  - Snapshots the logo pixels and precomputes a smooth Telea-inpainted fill ONCE
    from the surrounding border.
  - On subsequent frames, replaces ONLY pixels that still match the learned logo
    color (`|cur - logo_bg| <= MATCH_TOL`). Any subtitle drawn over that spot
    diverges from `logo_bg` and passes through 100% sharp and untouched.
  - Auto-expires if the logo stops matching for >= UNLOCK_SECONDS (scene cut).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class _LogoPatch:
    x0: int
    y0: int
    x1: int
    y1: int
    logo_bg: np.ndarray     # uint8 (h, w, 3) learned static logo pixels
    clean_fill: np.ndarray  # uint8 (h, w, 3) precomputed inpainted surround fill
    last_seen: float


class StaticPixelSuppressor:
    """Text-guided pixel-level logo eraser that preserves overlapping subtitles."""

    MATCH_TOL = 24
    UNLOCK_SECONDS = 10.0
    PAD_PX = 4

    def __init__(self):
        self._patches: list[_LogoPatch] = []
        self._shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self._patches.clear()
        self._shape = None

    @staticmethod
    def _overlaps(a: tuple[int, int, int, int], b: _LogoPatch) -> bool:
        iw = min(a[2], b.x1) - max(a[0], b.x0)
        ih = min(a[3], b.y1) - max(a[1], b.y0)
        if iw <= 0 or ih <= 0:
            return False
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b.x1 - b.x0) * (b.y1 - b.y0))
        return (iw * ih) / float(min(area_a, area_b)) >= 0.45

    def register_boxes(
        self,
        bgr: np.ndarray,
        local_boxes: list[tuple[int, int, int, int]],
        now: float,
    ) -> None:
        """Register confirmed static-text boxes (x0, y0, x1, y1 in crop coords)."""
        if bgr.ndim != 3:
            return
        h, w = bgr.shape[:2]
        if self._shape != (h, w):
            self._patches.clear()
            self._shape = (h, w)

        for bx0, by0, bx1, by1 in local_boxes:
            x0 = max(0, int(bx0) - self.PAD_PX)
            y0 = max(0, int(by0) - self.PAD_PX)
            x1 = min(w, int(bx1) + self.PAD_PX)
            y1 = min(h, int(by1) + self.PAD_PX)
            if x1 - x0 < 12 or y1 - y0 < 10:
                continue
            # Never lock a huge box covering most of the subtitle strip
            if (x1 - x0) > int(w * 0.45):
                continue
            if any(self._overlaps((x0, y0, x1, y1), p) for p in self._patches):
                continue

            # Expand slightly to grab border context for seamless Telea inpainting
            ctx = 10
            cx0, cy0 = max(0, x0 - ctx), max(0, y0 - ctx)
            cx1, cy1 = min(w, x1 + ctx), min(h, y1 + ctx)
            roi = bgr[cy0:cy1, cx0:cx1]
            mask = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
            mask[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = 255
            healed = cv2.inpaint(roi, mask, 5, cv2.INPAINT_TELEA)
            soft = cv2.GaussianBlur(healed, (9, 9), 0)
            healed[mask > 0] = soft[mask > 0]

            logo_bg = bgr[y0:y1, x0:x1].copy()
            clean_fill = healed[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0].copy()
            self._patches.append(_LogoPatch(x0, y0, x1, y1, logo_bg, clean_fill, now))

    def clean_for_ocr(self, bgr: np.ndarray, now: float) -> np.ndarray:
        """Selectively dissolve exposed pixels inside confirmed static-logo boxes."""
        if not self._patches or bgr.ndim != 3:
            return bgr
        h, w = bgr.shape[:2]
        if self._shape != (h, w):
            self._patches.clear()
            self._shape = (h, w)
            return bgr

        out: np.ndarray | None = None
        kept: list[_LogoPatch] = []

        for p in self._patches:
            cur = bgr[p.y0 : p.y1, p.x0 : p.x1]
            diff = cv2.absdiff(cur, p.logo_bg).max(axis=2)
            matches = diff <= self.MATCH_TOL
            match_ratio = float(np.count_nonzero(matches)) / float(matches.size)

            if match_ratio >= 0.20:
                p.last_seen = now
                if out is None:
                    out = bgr.copy()
                patch_out = out[p.y0 : p.y1, p.x0 : p.x1]
                patch_out[matches] = p.clean_fill[matches]
                kept.append(p)
            elif (now - p.last_seen) <= self.UNLOCK_SECONDS:
                # Temporarily covered by a subtitle or brief transition — keep patch, don't touch pixels!
                kept.append(p)

        self._patches = kept
        return out if out is not None else bgr

    def locked_rects_screen(self, offset_x: int, offset_y: int) -> list[tuple[int, int, int, int]]:
        """Screen-space rects of active logo patches for `Show area`."""
        return [
            (offset_x + p.x0, offset_y + p.y0, p.x1 - p.x0, p.y1 - p.y0)
            for p in self._patches
        ]
