"""Text-key static watermark filter & progressive-convergence caption-style SubtitleProfile.

Design principles (zero spatial "no-look" zones):
  1. Never lock screen coordinates or paint over pixels. Suppressing a region inside
     the subtitle lane inevitably bites upcoming subtitles that land on those pixels.
     `StaticFilter` suppresses ONLY boxes whose recognized text still matches a
     confirmed persistent non-subtitle string (>10s unchanged). Any new subtitle on
     the exact same pixels has different text and passes through 100% untouched.
  2. `SubtitleProfile` exploits the fact that subtitle renderers draw every glyph
     (Cyrillic or Latin) with the same text colour and
     stroke thickness at ~0° tilt, whereas in-video text (graphics, chart labels,
     slide headers, player UI) differs in at least one of these:
       - Only confirmed multi-word target-language subtitle lines teach the style,
         so chart labels or overlays on screen can never hijack it.
       - Converges over the first 10 distinct lines: no gate for lines 1-2, then a
         median-centered window that tightens to its final tolerances.
       - Relearns from scratch if 6 confident subtitle lines in a row stop matching.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import numpy as np

from .rules import edit_distance, fold_twins, is_known_russian, line_key
from .style import BoxStyle, Measure, keyed


STATIC_S = 10.0
STATIC_PX = 14.0
STATIC_SIMILAR = 0.25
LOCK_RELEASE_S = 8.0
TRACK_GRACE_S = 7.0


@dataclass
class OcrBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    score: float
    font_h: float = 0.0
    tilt_deg: float = 0.0
    style: BoxStyle | None = None                          # glyph measurements (core/style.py)
    keyed_cache: dict = field(default_factory=dict, repr=False)   # colour -> keyed Measure
    reject_reason: str = ""                                # why a filter dropped it (diagnostics tooltip)
    char_confs: tuple[float, ...] = field(default=(), repr=False) # per-char CTC probs aligned to `text`

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def effective_h(self) -> float:
        return self.font_h if self.font_h > 0.0 else self.height

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) * 0.5


@dataclass
class _Track:
    x0: float
    y0: float
    x1: float
    y1: float
    key: str
    first_seen: float
    last_seen: float


@dataclass
class _LockedKey:
    key: str
    last_seen: float


def _looks_like_real_subtitle(text: str) -> bool:
    """True when text is clearly a multi-word Russian phrase/sentence (never lock as a logo)."""
    words = [w for w in text.split() if len(w) >= 2 and any(c.isalpha() for c in w)]
    if len(words) < 2:
        return False
    known = sum(1 for w in words if is_known_russian(w.strip(".,!?:;\"'«»()-—")))
    if len(words) == 2:
        return known == 2
    return known >= 3


class StaticFilter:
    """Pure text-identity suppressor for persistent non-subtitle watermarks/badges."""

    def __init__(self, is_real_subtitle=None):
        self._tracks: list[_Track] = []
        self._locked_keys: list[_LockedKey] = []
        self._is_real_subtitle = is_real_subtitle or _looks_like_real_subtitle

    def reset(self) -> None:
        self._tracks.clear()
        self._locked_keys.clear()

    @staticmethod
    def _keys_match(a: str, b: str) -> bool:
        if not a or not b:
            return False
        if a == b:
            return True
        if min(len(a), len(b)) >= 5:
            cap = max(1, int(0.20 * max(len(a), len(b))))
            return edit_distance(a, b, cap) <= cap
        return False

    def filter(
        self, boxes: list[OcrBox], offset_x: int, offset_y: int, now: float
    ) -> list[OcrBox]:
        """Suppress persistent static strings without ever locking screen regions."""
        kept: list[OcrBox] = []
        used: set[int] = set()

        for box in boxes:
            sx0, sy0 = box.x0 + offset_x, box.y0 + offset_y
            sx1, sy1 = box.x1 + offset_x, box.y1 + offset_y
            fk = fold_twins(line_key(box.text))

            # Never track or suppress multi-word target-language subtitles
            if self._is_real_subtitle(box.text):
                kept.append(box)
                continue

            # Suppress ONLY if the recognized text itself matches a confirmed static string
            lk = next((k for k in self._locked_keys if self._keys_match(fk, k.key)), None)
            if lk is not None:
                lk.last_seen = now
                box.reject_reason = "static on-screen text (matches a locked persistent string)"
                continue

            matched_idx = None
            for i, tr in enumerate(self._tracks):
                if i in used:
                    continue
                if (
                    abs(tr.x0 - sx0) > STATIC_PX
                    or abs(tr.y0 - sy0) > STATIC_PX
                    or abs(tr.x1 - sx1) > STATIC_PX
                    or abs(tr.y1 - sy1) > STATIC_PX
                ):
                    continue
                cap = max(1, int(STATIC_SIMILAR * max(len(tr.key), len(fk))))
                if fk and tr.key and (fk == tr.key or edit_distance(fk, tr.key, cap) <= cap):
                    matched_idx = i
                    break

            if matched_idx is None:
                if fk:
                    self._tracks.append(_Track(sx0, sy0, sx1, sy1, fk, now, now))
                    used.add(len(self._tracks) - 1)
                kept.append(box)
                continue

            used.add(matched_idx)
            tr = self._tracks[matched_idx]
            tr.x0, tr.y0, tr.x1, tr.y1 = sx0, sy0, sx1, sy1
            tr.key = fk
            tr.last_seen = now
            if (now - tr.first_seen) >= STATIC_S:
                self._locked_keys.append(_LockedKey(fk, now))
                box.reject_reason = (
                    f"static on-screen text (same text in the same spot for {STATIC_S:.0f} s+)"
                )
            else:
                kept.append(box)

        # Drop any track overwritten at the same location by different text
        screen_boxes = [
            (
                b.x0 + offset_x,
                b.y0 + offset_y,
                b.x1 + offset_x,
                b.y1 + offset_y,
                fold_twins(line_key(b.text)),
            )
            for b in boxes
        ]

        def _overwritten(tr: _Track) -> bool:
            tr_area = max(1.0, (tr.x1 - tr.x0) * (tr.y1 - tr.y0))
            for bx0, by0, bx1, by1, bfk in screen_boxes:
                iw = min(bx1, tr.x1) - max(bx0, tr.x0)
                ih = min(by1, tr.y1) - max(by0, tr.y0)
                if iw <= 0 or ih <= 0:
                    continue
                if (iw * ih) / tr_area >= 0.35 and bfk and not self._keys_match(tr.key, bfk):
                    return True
            return False

        self._tracks = [
            tr
            for i, tr in enumerate(self._tracks)
            if i in used or ((now - tr.last_seen) <= TRACK_GRACE_S and not _overwritten(tr))
        ]
        self._locked_keys = [
            lk for lk in self._locked_keys if (now - lk.last_seen) <= LOCK_RELEASE_S
        ]
        return kept


def _color_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(np.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b))))


def _median_color(cols: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    arr = np.asarray(cols, dtype=np.float64)
    return tuple(float(v) for v in np.median(arr, axis=0))


class SubtitleProfile:
    """Progressive-convergence caption-style gate on stroke width and text colour
    (script-agnostic, so Latin words/lines in the same caption style pass).

    Learning:
      - Lines 1..OPEN_LINES-1: no style gate (everything flat passes).
      - From OPEN_LINES: the text POLARITY is chosen (dark ink vs light ink: whichever
        side's samples are most consistent in stroke and colour; ties -> the class that
        is usually the minority inside the box). The gate is centered on the median text
        colour of that side and on the median stroke re-measured keyed to that colour;
        tolerances tighten linearly until LOCK_LINES, then stay fixed.
    Checking a box (once the gate exists):
      1. primary: measure the glyphs within KEY_TOL of the learned text colour; pass if
         stroke and colour match. Mixed-colour lines pass on their learned-colour words.
      2. fallback: if that fails, pass when the keyed, dark-ink or light-ink measurement
         matches the learned stroke width alone (text that changed colour on the fly),
         or that width scaled by the box's text height (enlarged emphasis captions).
         Fallback passes count as hits for the relearn rule but never teach.
    Only confident target-language subtitle lines teach it; each distinct line once.
    If RELEARN_STREAK distinct confident subtitle lines in a row fail both checks, it
    forgets and relearns from scratch.
    """

    OPEN_LINES = 3            # distinct lines sampled before any style gate applies
    LOCK_LINES = 10           # distinct lines sampled before the gate is fully converged
    RECENT_KEYS = 12          # remembered line texts so rolling re-reads don't re-teach
    RELEARN_STREAK = 6        # consecutive distinct confident lines failing -> relearn
    MAX_TILT_DEG = 3.5        # Max rotation for multi-char boxes (rejects shirts/polar plots)
    POLARITY_MARGIN = 0.05    # consistency-score gap needed to override the minority rule
    # (tolerance when gate opens, tolerance once converged)
    STROKE_TOL = (0.70, 0.40)     # relative to learned stroke width
    TEXT_TOL = (120.0, 70.0)      # BGR distance from learned text colour
    MAX_EMPHASIS_SCALE = 1.5      # enlarged captions: stroke may grow with height, up to this factor

    def __init__(self, is_real_subtitle=None):
        self._is_real_subtitle = is_real_subtitle or _looks_like_real_subtitle
        self._samples: list[tuple[BoxStyle, float]] = []   # (style, height) per sampled line
        self._recent_keys: deque[str] = deque(maxlen=self.RECENT_KEYS)
        self._miss_streak = 0
        self._gate_cache: dict | None = None
        self.last_style_report: list[str] = []   # all style numbers for the last read (log)

    def reset(self) -> None:
        self._samples.clear()
        self._recent_keys.clear()
        self._miss_streak = 0
        self._gate_cache = None

    @classmethod
    def tilt_ok(cls, box: OcrBox) -> bool:
        h = box.effective_h
        if h <= 0.0:
            return False
        limit = cls.MAX_TILT_DEG if box.width >= h * 2.0 else 12.0
        return abs(box.tilt_deg) <= limit

    @property
    def converged(self) -> bool:
        return len(self._samples) >= self.LOCK_LINES

    # -- polarity & gate -----------------------------------------------------
    @staticmethod
    def _consistency(vals: list[Measure | None]) -> float:
        """Lower = more consistent (relative stroke MAD + median colour spread / 100)."""
        good = [v for v in vals if v is not None]
        if len(good) * 2 <= len(vals) or len(good) < 2:
            return float("inf")
        st = np.array([v[0] for v in good])
        med = float(np.median(st))
        col = _median_color([v[1] for v in good])
        return float(np.median(np.abs(st - med)) / max(med, 1e-6)) + float(
            np.median([_color_dist(v[1], col) for v in good])
        ) / 100.0

    def _polarity(self) -> str:
        cd = self._consistency([s.dark for s, _ in self._samples])
        cl = self._consistency([s.light for s, _ in self._samples])
        if abs(cd - cl) < self.POLARITY_MARGIN or (cd == cl == float("inf")):
            mins = [s.minority for s, _ in self._samples]
            return max(("dark", "light"), key=mins.count)
        return "dark" if cd < cl else "light"

    def _gate(self) -> dict | None:
        """Current style centers + tolerances, or None while the gate is open."""
        n = len(self._samples)
        if n < self.OPEN_LINES:
            return None
        if self._gate_cache is not None and self._gate_cache["n"] == n:
            return self._gate_cache
        pol = self._polarity()
        side = [getattr(s, pol) for s, _ in self._samples]
        side = [v for v in side if v is not None]
        if not side:
            return None
        text = _median_color([v[1] for v in side])
        # Stroke centre re-measured the same way boxes are checked (keyed to the colour)
        strokes = []
        for s, _ in self._samples:
            k = keyed(s.crop, text)
            strokes.append(k[0] if k is not None else (getattr(s, pol) or (0.0,))[0])
        strokes = [v for v in strokes if v > 0.0]
        frac = min(1.0, (n - self.OPEN_LINES) / float(self.LOCK_LINES - self.OPEN_LINES))

        def lerp(t: tuple[float, float]) -> float:
            return t[0] - (t[0] - t[1]) * frac

        self._gate_cache = {
            "n": n,
            "pol": pol,
            "stroke": float(np.median(strokes)) if strokes else float(np.median([v[0] for v in side])),
            "text": text,
            "h": float(np.median([h for _, h in self._samples])),
            "stroke_tol": lerp(self.STROKE_TOL),
            "text_tol": lerp(self.TEXT_TOL),
        }
        return self._gate_cache

    # -- checking ------------------------------------------------------------
    @staticmethod
    def _has_style(b: OcrBox) -> bool:
        return b.style is not None and (b.style.dark is not None or b.style.light is not None)

    @staticmethod
    def _keyed(b: OcrBox, g: dict) -> Measure | None:
        k = tuple(round(v) for v in g["text"])
        if k not in b.keyed_cache:
            b.keyed_cache[k] = keyed(b.style.crop if b.style else None, g["text"])
        return b.keyed_cache[k]

    @staticmethod
    def _stroke_ok(m: Measure | None, g: dict, scale: float = 1.0) -> bool:
        want = g["stroke"] * scale
        return m is not None and abs(m[0] - want) <= want * g["stroke_tol"]

    def _check(self, b: OcrBox, g: dict) -> str:
        """'ok' (keyed stroke + colour match), 'fallback' (stroke only), or 'fail'."""
        m = self._keyed(b, g)
        if self._stroke_ok(m, g) and _color_dist(m[1], g["text"]) <= g["text_tol"]:
            return "ok"
        cands = [m] + ([b.style.dark, b.style.light] if b.style else [])
        # Emphasis / enlarged captions: stroke grows with text size
        scale = min(self.MAX_EMPHASIS_SCALE, max(1.0, b.effective_h / g["h"])) if g.get("h") else 1.0
        if any(self._stroke_ok(c, g) or self._stroke_ok(c, g, scale) for c in cands):
            return "fallback"
        return "fail"

    def _style_failures(self, b: OcrBox, g: dict) -> str:
        """Human-readable reason a box failed both checks, with the numbers."""
        m = self._keyed(b, g)
        lim = g["stroke"] * g["stroke_tol"]
        if m is None:
            parts = ["no glyphs in the learned text colour"]
        else:
            parts = []
            if not self._stroke_ok(m, g):
                parts.append(f"stroke {m[0]:.1f}px, learned {g['stroke']:.1f}px ±{lim:.1f}")
            d = _color_dist(m[1], g["text"])
            if d > g["text_tol"]:
                parts.append(f"text colour off by {d:.0f}, limit {g['text_tol']:.0f}")
        alt = [
            f"{name} {v[0]:.1f}px"
            for name, v in (("dark", b.style.dark if b.style else None), ("light", b.style.light if b.style else None))
            if v is not None
        ]
        parts.append("stroke-only fallback failed (" + (", ".join(alt) if alt else "nothing measurable") + ")")
        return "; ".join(parts)

    def _style_report(self, flat: list[OcrBox], g: dict) -> list[str]:
        """Every style measurement of every checked box vs. the current criteria."""
        def col(c) -> str:
            return "(%d,%d,%d)" % tuple(int(round(v)) for v in c) if c is not None else "none"

        def ms(v: Measure | None) -> str:
            return f"{v[0]:.2f}/{col(v[1])}" if v is not None else "none"

        lim = g["stroke"] * g["stroke_tol"]
        lines = [
            f"STYLE n={min(len(self._samples), self.LOCK_LINES)}/{self.LOCK_LINES} pol={g['pol']}"
            f" learned stroke={g['stroke']:.2f} text={col(g['text'])}"
            f" limits stroke±{lim:.2f} text≤{g['text_tol']:.0f}"
        ]
        for b in flat:
            res = self._check(b, g)
            tag = {"ok": "ok  ", "fallback": "FBK ", "fail": "FAIL"}[res]
            m = self._keyed(b, g)
            if m is not None:
                kd = f"keyed stroke={m[0]:.2f} Δ{abs(m[0] - g['stroke']):.2f} text={col(m[1])} Δ{_color_dist(m[1], g['text']):.0f}"
            else:
                kd = "keyed none"
            st = b.style
            lines.append(
                f"  {tag} {b.text!r} ({b.effective_h:.0f}px) {kd}"
                f" | dark {ms(st.dark if st else None)} light {ms(st.light if st else None)}"
            )
        return lines

    def state_text(self) -> str:
        n = min(len(self._samples), self.LOCK_LINES)
        if n < self.OPEN_LINES:
            phase = "open"
        elif n < self.LOCK_LINES:
            phase = "learning"
        else:
            phase = "locked"
        g = self._gate()
        pol = f", {g['pol']} text" if g else ""
        return f"Style filter: {phase} ({n}/{self.LOCK_LINES} lines learned{pol})"

    @property
    def mode_height(self) -> float | None:
        """Median line height of the sampled lines (informational only; not a gate)."""
        if len(self._samples) < self.OPEN_LINES:
            return None
        return float(np.median([h for _, h in self._samples]))

    @staticmethod
    def _chars(text: str) -> int:
        return sum(1 for c in text if not c.isspace())

    def _seen_recently(self, key: str) -> bool:
        return any(StaticFilter._keys_match(key, k) for k in self._recent_keys)

    def filter(self, boxes: list[OcrBox]) -> list[OcrBox]:
        self.last_style_report = []
        if not boxes:
            return []

        # 1. Drop tilted scene/polar-plot text immediately (even before convergence)
        flat: list[OcrBox] = []
        for b in boxes:
            if b.effective_h < 10.0:
                b.reject_reason = f"too small: {b.effective_h:.0f}px, minimum 10px"
            elif not self.tilt_ok(b):
                limit = self.MAX_TILT_DEG if b.width >= b.effective_h * 2.0 else 12.0
                b.reject_reason = f"tilted {abs(b.tilt_deg):.1f}°, limit {limit:.1f}°"
            else:
                flat.append(b)
        if not flat:
            return []

        # 2. Confident target-language subtitle lines teach the style gate
        g = self._gate()
        for b in flat:
            if not (
                b.score >= 0.78
                and self._chars(b.text) >= 4
                and self._has_style(b)
                and self._is_real_subtitle(b.text)
            ):
                continue
            key = fold_twins(line_key(b.text))
            if not key or self._seen_recently(key):
                continue
            self._recent_keys.append(key)
            res = self._check(b, g) if g is not None else "ok"
            if not self.converged:
                if res == "ok":
                    self._samples.append((b.style, b.effective_h))
                    g = self._gate()
            elif res != "fail":
                self._miss_streak = 0
            else:
                self._miss_streak += 1
                if self._miss_streak >= self.RELEARN_STREAK:
                    self.reset()
                    g = None
                    break

        # 3. Style gate: open -> median-centered, tightening -> converged
        if g is None:
            return flat
        self.last_style_report = self._style_report(flat, g)
        passed: list[OcrBox] = []
        for b in flat:
            if self._check(b, g) != "fail":
                passed.append(b)
            else:
                b.reject_reason = "style: " + self._style_failures(b, g)
        return passed
