"""Adaptive Hotspot + Guard Strips + Manual X/Y/W/H targeting.

Two modes:
  - Auto Hotspot (default):
      Starts on a generous bottom envelope of the video monitor (trimmed 5% off
      the outer left/right edges so corner watermarks are excluded). Once >=3
      confirmed non-static Cyrillic detections arrive, locks a tight Hot Zone
      around the learned bottom baseline and line height, plus an Upper Guard
      Strip that automatically expands upward when YouTube bursts to 3 lines.
      Re-discovers automatically if subtitles vanish for >10s (e.g. fullscreen).
  - Manual:
      Entered immediately when the user edits X/Y/W/H or nudges with the 15px
      D-pad. Uses exact user coordinates until Auto is clicked again.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import os
import time

import numpy as np

from .capture import Rect


@dataclass(frozen=True)
class ScanPlan:
    """What the pipeline should grab and inspect on this cycle."""

    envelope: Rect          # Outer rect to grab (cheap)
    active: Rect            # Primary OCR crop inside screen coords
    upper_guard: Rect | None  # Strip directly above `active` to detect 3-line bursts
    locked: bool            # True once hotspot has converged (or in manual mode)
    manual: bool


class RegionManager:
    LOCK_SAMPLES = 3
    SILENCE_REDISCOVER_S = 10.0
    PROBE_INTERVAL_S = 2.0

    def __init__(self, monitor: Rect, settings_path: str | None = None):
        self.monitor = monitor
        self._settings_path = settings_path
        self.manual = False
        self._manual_rect = self._default_envelope(monitor)

        # Learned geometry in screen coordinates (auto mode)
        self._envelope = self._default_envelope(monitor)
        self._line_hs: deque[float] = deque(maxlen=24)
        self._bottoms: deque[float] = deque(maxlen=24)
        self._x_lefts: deque[float] = deque(maxlen=24)
        self._x_rights: deque[float] = deque(maxlen=24)
        self._hot: Rect | None = None
        self._last_cyr_at: float = 0.0
        self._last_probe_at: float = 0.0

        self._load_settings()

    @staticmethod
    def _default_envelope(mon: Rect) -> Rect:
        """Bottom 34% of the video monitor, inset 5% on left/right edges."""
        margin_x = int(mon.w * 0.05)
        h = max(180, min(420, int(mon.h * 0.34)))
        return Rect(mon.x + margin_x, mon.y + mon.h - h, mon.w - 2 * margin_x, h).clamped(mon)

    # -- public controls -----------------------------------------------------
    @property
    def current_rect(self) -> Rect:
        if self.manual:
            return self._manual_rect
        return self._hot or self._envelope

    @property
    def learned_line_height(self) -> float | None:
        if len(self._line_hs) < self.LOCK_SAMPLES:
            return None
        return float(np.median(self._line_hs))

    def set_manual(self, rect: Rect) -> Rect:
        self.manual = True
        self._manual_rect = rect.clamped(self.monitor)
        self._save_settings()
        return self._manual_rect

    def nudge(self, dx: int, dy: int) -> Rect:
        """Shift top-left corner by (dx, dy) pixels and enter manual mode."""
        base = self.current_rect
        return self.set_manual(Rect(base.x + dx, base.y + dy, base.w, base.h))

    def set_auto(self) -> Rect:
        """Return to adaptive hotspot mode and re-discover cleanly."""
        self.manual = False
        self._line_hs.clear()
        self._bottoms.clear()
        self._x_lefts.clear()
        self._x_rights.clear()
        self._hot = None
        self._last_cyr_at = 0.0
        self._last_probe_at = 0.0
        self._envelope = self._default_envelope(self.monitor)
        self._save_settings()
        return self._envelope

    # -- scan planning -------------------------------------------------------
    def plan(self, now: float | None = None) -> ScanPlan:
        now = time.monotonic() if now is None else now
        if self.manual:
            r = self._manual_rect
            return ScanPlan(envelope=r, active=r, upper_guard=None, locked=True, manual=True)

        if self._hot is None:
            return ScanPlan(
                envelope=self._envelope,
                active=self._envelope,
                upper_guard=None,
                locked=False,
                manual=False,
            )

        # If quiet for >SILENCE_REDISCOVER_S, periodically probe full envelope
        if self._last_cyr_at and (now - self._last_cyr_at) >= self.SILENCE_REDISCOVER_S:
            if (now - self._last_probe_at) >= self.PROBE_INTERVAL_S:
                self._last_probe_at = now
                return ScanPlan(
                    envelope=self._envelope,
                    active=self._envelope,
                    upper_guard=None,
                    locked=False,
                    manual=False,
                )

        lh = self.learned_line_height or 36.0
        guard_h = max(28, int(round(lh * 1.6)))
        gy = max(self._envelope.y, self._hot.y - guard_h)
        gh = self._hot.y - gy
        guard = Rect(self._hot.x, gy, self._hot.w, gh) if gh >= 16 else None

        # Grab union of upper guard + hot zone (still much smaller than full monitor)
        env_y = guard.y if guard is not None else self._hot.y
        env_h = (self._hot.y + self._hot.h) - env_y
        grab_rect = Rect(self._hot.x, env_y, self._hot.w, env_h).clamped(self.monitor)
        return ScanPlan(
            envelope=grab_rect,
            active=self._hot,
            upper_guard=guard,
            locked=True,
            manual=False,
        )

    def expanded_up(self, active: Rect) -> Rect:
        """Expand `active` upward to capture a 3rd subtitle line."""
        lh = self.learned_line_height or 38.0
        extra = max(36, int(round(lh * 1.65)))
        ny = max(self._envelope.y, active.y - extra)
        nh = (active.y + active.h) - ny
        return Rect(active.x, ny, active.w, nh).clamped(self.monitor)

    def expanded_wide(self, active: Rect) -> Rect:
        """Expand horizontally to full envelope width when a line crowds the edge."""
        return Rect(self._envelope.x, active.y, self._envelope.w, active.h).clamped(self.monitor)

    def crowds_top(self, boxes_local: list[tuple[float, float, float, float]]) -> bool:
        """True if any detected box sits close enough to the top edge to risk clipping a 3rd line."""
        if not boxes_local or self.manual:
            return False
        lh = self.learned_line_height or 36.0
        top = min(b[1] for b in boxes_local)
        return top <= max(8.0, lh * 0.35)

    def crowds_sides(
        self, boxes_local: list[tuple[float, float, float, float]], crop_w: int
    ) -> bool:
        if not boxes_local or self.manual or self._hot is None:
            return False
        lh = self.learned_line_height or 36.0
        pad = max(10.0, lh * 0.45)
        left = min(b[0] for b in boxes_local)
        right = max(b[2] for b in boxes_local)
        can_grow_l = self._hot.x > self._envelope.x + 8
        can_grow_r = (self._hot.x + self._hot.w) < (self._envelope.x + self._envelope.w - 8)
        return (can_grow_l and left <= pad) or (can_grow_r and (crop_w - right) <= pad)

    def observe(
        self,
        crop_origin: Rect,
        cyr_boxes_local: list[tuple[float, float, float, float]],
        now: float | None = None,
    ) -> None:
        """Feed confirmed non-static Cyrillic detections into the hotspot model."""
        if not cyr_boxes_local:
            return
        now = time.monotonic() if now is None else now
        self._last_cyr_at = now
        if self.manual:
            return

        heights = [b[3] - b[1] for b in cyr_boxes_local if (b[3] - b[1]) >= 10.0]
        if not heights:
            return
        med_h = float(np.median(heights))
        self._line_hs.append(med_h)

        # Convert to screen coordinates
        sx0 = min(b[0] for b in cyr_boxes_local) + crop_origin.x
        sx1 = max(b[2] for b in cyr_boxes_local) + crop_origin.x
        sy1 = max(b[3] for b in cyr_boxes_local) + crop_origin.y

        self._bottoms.append(sy1)
        self._x_lefts.append(sx0)
        self._x_rights.append(sx1)

        if len(self._line_hs) < self.LOCK_SAMPLES:
            return

        lh = float(np.median(self._line_hs))
        # Bottom baseline is the 90th percentile of observed bottoms + half a line pad
        y_bot = int(round(float(np.percentile(self._bottoms, 90)) + lh * 0.55))
        # Standard hot band holds ~2.35 lines (guard strip handles 3-line bursts)
        band_h = max(int(round(lh * 2.45)), 84)
        y_top = max(self._envelope.y, y_bot - band_h)
        y_bot = min(self._envelope.y + self._envelope.h, max(y_bot, y_top + 64))

        # Horizontal bounds: widest seen + generous symmetric margin around monitor center
        pad_x = max(80, int(round(lh * 3.0)))
        obs_l = int(min(self._x_lefts)) - pad_x
        obs_r = int(max(self._x_rights)) + pad_x
        # Keep symmetric around monitor center so short lines don't starve long centered lines
        center_x = self._envelope.x + self._envelope.w / 2.0
        half_w = max(center_x - obs_l, obs_r - center_x, self._envelope.w * 0.36)
        x_l = max(self._envelope.x, int(round(center_x - half_w)))
        x_r = min(self._envelope.x + self._envelope.w, int(round(center_x + half_w)))

        self._hot = Rect(x_l, y_top, max(160, x_r - x_l), max(64, y_bot - y_top)).clamped(
            self.monitor
        )

    def height_ok(self, box_h: float) -> bool:
        """Deterministic glyph-height sanity check (auto hotspot mode only).

        In manual mode the user explicitly scoped the box, so never silently
        discard boxes based on stale cold-start heights.
        """
        if self.manual:
            return box_h >= 10.0
        lh = self.learned_line_height
        if lh is None:
            return box_h >= 10.0
        return (lh * 0.45) <= box_h <= (lh * 2.40)

    # -- persistence ---------------------------------------------------------
    def _load_settings(self) -> None:
        if not self._settings_path or not os.path.isfile(self._settings_path):
            return
        try:
            with open(self._settings_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("manual"), bool):
                self.manual = data["manual"]
            r = data.get("rect")
            if isinstance(r, list) and len(r) == 4:
                self._manual_rect = Rect(*(int(v) for v in r)).clamped(self.monitor)
        except Exception:  # noqa: BLE001
            pass

    def _save_settings(self) -> None:
        if not self._settings_path:
            return
        try:
            os.makedirs(os.path.dirname(self._settings_path), exist_ok=True)
            data = {}
            if os.path.isfile(self._settings_path):
                with open(self._settings_path, encoding="utf-8") as f:
                    data = json.load(f)
            data["manual"] = self.manual
            data["rect"] = list(self._manual_rect.as_tuple())
            with open(self._settings_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:  # noqa: BLE001
            pass
