"""Cross-platform monitor discovery and fast screen region capture.

Supports:
  - Windows / X11 via in-process `mss` (no subprocess overhead; returns BGRA
    directly so idle change-gate polls never copy into BGR).
  - Linux wlroots Wayland (Raspberry Pi 5 / labwc / sway) via `wlr-randr` + `grim`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import shutil
import subprocess
import sys
import threading

import cv2
import numpy as np


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    def clamped(self, bounds: "Rect") -> "Rect":
        w = max(24, min(int(self.w), bounds.w))
        h = max(20, min(int(self.h), bounds.h))
        x = max(bounds.x, min(int(self.x), bounds.x + bounds.w - w))
        y = max(bounds.y, min(int(self.y), bounds.y + bounds.h - h))
        return Rect(x, y, w, h)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    def as_mss(self) -> dict[str, int]:
        return {"left": self.x, "top": self.y, "width": self.w, "height": self.h}


@dataclass(frozen=True)
class Monitor:
    name: str
    rect: Rect

    @property
    def area(self) -> int:
        return self.rect.w * self.rect.h


def _use_wayland_tools() -> bool:
    return (
        sys.platform.startswith("linux")
        and bool(os.environ.get("WAYLAND_DISPLAY"))
        and bool(shutil.which("grim"))
        and bool(shutil.which("wlr-randr"))
    )


def list_monitors() -> list[Monitor]:
    """Return all enabled monitors in desktop layout coordinates."""
    if _use_wayland_tools():
        out = subprocess.run(
            ["wlr-randr", "--json"], capture_output=True, text=True, check=True
        ).stdout
        found: list[Monitor] = []
        for item in json.loads(out):
            if not item.get("enabled"):
                continue
            mode = next((m for m in item.get("modes", []) if m.get("current")), None)
            if mode is None:
                continue
            pos = item.get("position") or {"x": 0, "y": 0}
            found.append(
                Monitor(
                    name=str(item.get("name", f"out-{len(found)}")),
                    rect=Rect(
                        int(pos["x"]),
                        int(pos["y"]),
                        int(mode["width"]),
                        int(mode["height"]),
                    ),
                )
            )
        if found:
            return found

    import mss

    with mss.mss() as sct:
        mons = sct.monitors[1:] or sct.monitors[:1]
        return [
            Monitor(
                name=f"display-{i}",
                rect=Rect(int(m["left"]), int(m["top"]), int(m["width"]), int(m["height"])),
            )
            for i, m in enumerate(mons, 1)
        ]


def pick_monitors() -> tuple[Monitor, Monitor | None]:
    """Choose (video_monitor, reader_monitor).

    Honors `SUBS_OUTPUT=<name>` when set, otherwise picks the leftmost monitor
    for video and the largest remaining monitor for the reader window.
    """
    mons = list_monitors()
    want = os.environ.get("SUBS_OUTPUT")
    video = next((m for m in mons if m.name == want), None) if want else None
    video = video or min(mons, key=lambda m: (m.rect.x, m.rect.y))
    others = [m for m in mons if m.rect != video.rect]
    reader = max(others, key=lambda m: m.area) if others else None
    return video, reader


class ScreenCapture:
    """Fast capture backend returning raw frames (BGRA on mss, BGR on grim).

    On Wayland, supports 1-frame-ahead asynchronous `grim` prefetching so the
    next screen grab overlaps with MNN OCR inference instead of stalling the
    pipeline by ~150 ms per active frame.
    """

    def __init__(self):
        self._wayland = _use_wayland_tools()
        self._sct = None
        self._tid: int | None = None
        self._prefetch_proc: subprocess.Popen | None = None
        self._prefetch_rect: Rect | None = None

    @property
    def is_wayland(self) -> bool:
        return self._wayland

    def _ensure_mss(self):
        import mss

        tid = threading.get_ident()
        if self._sct is None or self._tid != tid:
            self.close()
            self._sct = mss.mss()
            self._tid = tid

    @staticmethod
    def _decode_ppm(data: bytes) -> np.ndarray:
        # PPM P6 header: P6\n<w> <h>\n255\n<rgb bytes> -> SIMD contiguous BGR in one pass
        pos = 0
        for _ in range(3):
            pos = data.index(b"\n", pos) + 1
        pw, ph = (int(v) for v in data[3:pos].split()[:2])
        rgb = np.frombuffer(data, np.uint8, pw * ph * 3, pos).reshape(ph, pw, 3)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _spawn_grim(self, rect: Rect) -> subprocess.Popen:
        return subprocess.Popen(
            [
                "grim",
                "-g",
                f"{rect.x},{rect.y} {rect.w}x{rect.h}",
                "-t",
                "ppm",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def prefetch(self, rect: Rect) -> None:
        """Start an asynchronous `grim` grab for `rect` to overlap with OCR."""
        if not self._wayland or self._prefetch_proc is not None:
            return
        try:
            self._prefetch_proc = self._spawn_grim(rect)
            self._prefetch_rect = rect
        except Exception:  # noqa: BLE001
            self._prefetch_proc = None
            self._prefetch_rect = None

    def cancel_prefetch(self) -> None:
        proc = self._prefetch_proc
        self._prefetch_proc = None
        self._prefetch_rect = None
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=0.5)
            except Exception:  # noqa: BLE001
                pass

    def grab(self, rect: Rect) -> np.ndarray:
        """Grab `rect` and return a 3- or 4-channel uint8 array (BGR or BGRA)."""
        if self._wayland:
            if self._prefetch_proc is not None:
                proc = self._prefetch_proc
                pre_rect = self._prefetch_rect
                self._prefetch_proc = None
                self._prefetch_rect = None
                if pre_rect == rect:
                    data, _ = proc.communicate()
                    if proc.returncode == 0 and data:
                        return self._decode_ppm(data)
                else:
                    try:
                        proc.kill()
                        proc.wait(timeout=0.5)
                    except Exception:  # noqa: BLE001
                        pass

            data = subprocess.run(
                [
                    "grim",
                    "-g",
                    f"{rect.x},{rect.y} {rect.w}x{rect.h}",
                    "-t",
                    "ppm",
                    "-",
                ],
                capture_output=True,
                check=True,
            ).stdout
            return self._decode_ppm(data)

        self._ensure_mss()
        shot = self._sct.grab(rect.as_mss())
        return np.asarray(shot)  # BGRA view, zero copy

    @staticmethod
    def to_bgr(frame: np.ndarray) -> np.ndarray:
        """Convert BGRA -> contiguous BGR only when actually running OCR."""
        if frame.ndim == 3 and frame.shape[2] == 3 and frame.flags["C_CONTIGUOUS"]:
            return frame
        if frame.ndim == 3 and frame.shape[2] == 4:
            return np.ascontiguousarray(frame[:, :, :3])
        return np.ascontiguousarray(frame)

    def close(self):
        self.cancel_prefetch()
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:  # noqa: BLE001
                pass
            self._sct = None
            self._tid = None
