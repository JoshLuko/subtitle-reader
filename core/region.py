"""Fixed manual X/Y/W/H subtitle targeting box (shared across all languages).

The targeting box is shaped exclusively via the `Show area` menu (`X`, `Y`, `W`, `H`
inputs + 15px D-pad) and persisted in `settings.json` so switching languages or
restarting never moves or resizes your capture zone.
"""

from __future__ import annotations

import json
import os

from .capture import Rect


def write_settings(path: str, data: dict) -> None:
    """Write settings.json atomically (temp file + rename): a crash or power loss
    mid-write can never leave a truncated file that silently resets language/area."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


class RegionManager:
    def __init__(self, monitor: Rect, settings_path: str | None = None):
        self.monitor = monitor
        self._settings_path = settings_path
        self._rect = self._default_rect(monitor)
        self._load_settings()

    @staticmethod
    def _default_rect(mon: Rect) -> Rect:
        """Initial fallback box on a fresh install before the user sets coordinates."""
        margin_x = int(mon.w * 0.05)
        h = max(120, min(260, int(mon.h * 0.20)))
        return Rect(mon.x + margin_x, mon.y + mon.h - h, mon.w - 2 * margin_x, h).clamped(mon)

    @property
    def current_rect(self) -> Rect:
        return self._rect

    def set_manual(self, rect: Rect) -> Rect:
        self._rect = rect.clamped(self.monitor)
        self._save_settings()
        return self._rect

    def nudge(self, dx: int, dy: int) -> Rect:
        """Shift top-left corner by (dx, dy) pixels."""
        r = self._rect
        return self.set_manual(Rect(r.x + dx, r.y + dy, r.w, r.h))

    def _load_settings(self) -> None:
        if not self._settings_path or not os.path.isfile(self._settings_path):
            return
        try:
            with open(self._settings_path, encoding="utf-8") as f:
                data = json.load(f)
            r = data.get("rect")
            if isinstance(r, list) and len(r) == 4:
                self._rect = Rect(*(int(v) for v in r)).clamped(self.monitor)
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
            # Clean up any legacy auto/per-lang keys while preserving shared UI prefs
            for legacy_key in ("manual", "manual_zh", "rect_zh"):
                data.pop(legacy_key, None)
            data["rect"] = list(self._rect.as_tuple())
            write_settings(self._settings_path, data)
        except Exception:  # noqa: BLE001
            pass
