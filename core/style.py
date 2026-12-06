"""Glyph-only caption style measurement (stroke width, text colour, baseline tilt).

Shared by `core/ocr.py` (per-box measurement right after OCR) and `core/static.py`
(`SubtitleProfile`, which re-measures boxes keyed to the learned text colour).

Measurement pipeline for an ink mask over a crop:
  - 8-connected components; drop those touching the crop border (DBNet overshoot
    pulls in video / the neighbouring caption row, which always runs off the crop)
    and those larger than a glyph (h > 1.6x or w > 3x the median component height).
  - stroke = 2 * glyph area / glyph contour length (continuous).
  - colour = median BGR of the eroded glyph interiors (no anti-aliased edges).
  - tilt   = Theil-Sen slope of letter bottom-centres in the dominant row.

Ink masks:
  - Otsu on the original box gives a threshold; both sides are measured ("dark" and
    "light"), since burned-in subtitles (white fill + dark outline over video) put
    the real text on either side depending on the background.
  - Once the text colour is learned, `keyed()` takes as ink every pixel within
    KEY_TOL of that colour, which separates white text from bright scenery that a
    single threshold would merge with it.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

KEY_TOL = 60.0          # BGR distance from the learned text colour that counts as ink
CROP_MARGIN = 0.3       # box expansion per side, in box heights

Measure = tuple[float, tuple[float, float, float]]   # (stroke px, text BGR)


@dataclass
class BoxStyle:
    dark: Measure | None            # dark pixels as ink
    light: Measure | None           # light pixels as ink
    minority: str                   # "dark" / "light": the minority class inside the box
    tilt: float | None              # glyph-baseline tilt (deg) of the minority class
    crop: np.ndarray | None         # expanded BGR crop, for keyed re-measurement


def _measure_mask(crop: np.ndarray, mask: np.ndarray, want_tilt: bool = False):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return None, None
    H, W = mask.shape
    x, y, w, h, area = (stats[1:, i] for i in range(5))
    inner = (x > 0) & (y > 0) & (x + w < W) & (y + h < H) & (area >= 6)
    if not inner.any():
        return None, None
    med_h = float(np.median(h[inner]))
    keep = inner & (h <= 1.6 * med_h) & (w <= 3.0 * med_h)
    if not keep.any():
        return None, None
    lut = np.zeros(n, dtype=np.uint8)
    lut[1:][keep] = 1
    glyphs = lut[labels]
    contours, _ = cv2.findContours(glyphs, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in contours)
    total = int(glyphs.sum())
    if perim <= 0.0 or total < 20:
        return None, None
    stroke = 2.0 * total / perim
    core = cv2.erode(glyphs, np.ones((3, 3), np.uint8)) > 0
    sel = core if int(core.sum()) >= 20 else glyphs > 0
    colour = tuple(float(v) for v in np.median(crop[sel], axis=0))

    tilt: float | None = None
    if want_tilt:
        # letter-sized glyphs only (dots, breves, commas are too short), dominant row only
        letter = keep & (h >= 0.5 * med_h)
        if int(letter.sum()) >= 3:
            bottoms = (y + h).astype(np.float64)
            row_y = float(np.median(bottoms[letter]))
            letter = letter & (np.abs(bottoms - row_y) <= 0.5 * med_h)
        if int(letter.sum()) >= 3:
            bx = (x[letter] + 0.5 * w[letter]).astype(np.float64)
            by = (y[letter] + h[letter]).astype(np.float64)
            iu = np.triu_indices(bx.size, 1)
            dxu = (bx[None, :] - bx[:, None])[iu]
            dyu = (by[None, :] - by[:, None])[iu]
            ok = np.abs(dxu) >= 1.0
            if ok.any():
                tilt = abs(math.degrees(math.atan(float(np.median(dyu[ok] / dxu[ok])))))
    return (stroke, colour), tilt


def box_style(bgr: np.ndarray, ix0: int, iy0: int, ix1: int, iy1: int) -> BoxStyle:
    """Measure a detected line both ways (dark ink / light ink) on its expanded crop."""
    fh, fw = bgr.shape[:2]
    m = int(round(CROP_MARGIN * max(1, iy1 - iy0)))
    cx0, cy0 = max(0, ix0 - m), max(0, iy0 - m)
    cx1, cy1 = min(fw, ix1 + m), min(fh, iy1 + m)
    crop = bgr[cy0:cy1, cx0:cx1]
    if crop.shape[0] < 6 or crop.shape[1] < 6:
        return BoxStyle(None, None, "dark", None, None)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Threshold + minority class come from the ORIGINAL box: the expanded margin can be
    # mostly video and would otherwise decide which class looks like "text".
    box_gray = gray[iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0]
    if box_gray.size < 36:
        return BoxStyle(None, None, "dark", None, None)
    thr, _ = cv2.threshold(box_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    minority = "dark" if float((box_gray <= thr).mean()) <= 0.5 else "light"
    dark_mask = gray <= thr
    dark, dark_tilt = _measure_mask(crop, dark_mask, want_tilt=(minority == "dark"))
    light, light_tilt = _measure_mask(crop, ~dark_mask, want_tilt=(minority == "light"))
    tilt = dark_tilt if minority == "dark" else light_tilt
    return BoxStyle(dark, light, minority, tilt, crop.copy())


def keyed(crop: np.ndarray | None, colour: tuple[float, float, float], tol: float = KEY_TOL) -> Measure | None:
    """Measure the glyphs whose pixels lie within `tol` BGR distance of `colour`."""
    if crop is None:
        return None
    diff = crop.astype(np.float32) - np.asarray(colour, dtype=np.float32)
    mask = np.einsum("ijk,ijk->ij", diff, diff) <= tol * tol
    meas, _ = _measure_mask(crop, mask)
    return meas
