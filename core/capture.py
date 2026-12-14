"""Cross-platform monitor discovery and fast screen region capture.

Supports:
  - Windows / X11 via in-process `mss` (no subprocess overhead; returns BGRA
    directly so idle change-gate polls never copy into BGR).
  - Linux wlroots Wayland (Raspberry Pi 5 / labwc / sway):
      1. Primary: persistent `zwlr_screencopy_manager_v1` C helper (`wlr_capture.c`),
         keeping one Wayland connection + reusable `memfd` `wl_shm` buffer open
         across frames (~2 ms CPU, zero fork/pipe/PPM overhead, returns BGRA).
      2. Fallback: `grim` with 1-frame-ahead async `prefetch()` overlap.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import logging
import os
import shutil
import subprocess
import sys
import threading

import cv2
import numpy as np


log = logging.getLogger("subtitles.capture")

_HERE = os.path.dirname(os.path.abspath(__file__))
_WLR_C_PATH = os.path.join(_HERE, "wlr_capture.c")
_WLR_SO_PATH = os.path.join(_HERE, "libwlr_capture.so")
_WLR_LIB_LOCK = threading.Lock()
_WLR_LIB: ctypes.CDLL | None = None
_WLR_LIB_TRIED = False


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


def _is_wayland_session() -> bool:
    return sys.platform.startswith("linux") and bool(os.environ.get("WAYLAND_DISPLAY"))


def _use_wayland_tools() -> bool:
    return (
        _is_wayland_session()
        and bool(shutil.which("grim"))
        and bool(shutil.which("wlr-randr"))
    )


def _load_wlr_lib() -> ctypes.CDLL | None:
    """Load (and auto-compile if needed) `libwlr_capture.so` on Linux Wayland."""
    global _WLR_LIB, _WLR_LIB_TRIED
    if not _is_wayland_session():
        return None
    if _WLR_LIB_TRIED:
        return _WLR_LIB
    with _WLR_LIB_LOCK:
        if _WLR_LIB_TRIED:
            return _WLR_LIB
        _WLR_LIB_TRIED = True
        try:
            need_build = not os.path.isfile(_WLR_SO_PATH)
            if not need_build and os.path.isfile(_WLR_C_PATH):
                need_build = os.path.getmtime(_WLR_C_PATH) > os.path.getmtime(_WLR_SO_PATH)
            if need_build and os.path.isfile(_WLR_C_PATH) and shutil.which("gcc"):
                tmp_so = f"{_WLR_SO_PATH}.{os.getpid()}.tmp"
                res = subprocess.run(
                    ["gcc", "-O2", "-shared", "-fPIC", _WLR_C_PATH, "-o", tmp_so, "-ldl"],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0:
                    os.replace(tmp_so, _WLR_SO_PATH)
                else:
                    log.warning("Failed to compile wlr_capture.c: %s", res.stderr.strip())
                    try:
                        os.unlink(tmp_so)
                    except OSError:
                        pass
            if not os.path.isfile(_WLR_SO_PATH):
                return None
            lib = ctypes.CDLL(_WLR_SO_PATH)
            lib.wlr_capturer_open.argtypes = []
            lib.wlr_capturer_open.restype = ctypes.c_void_p
            lib.wlr_capturer_close.argtypes = [ctypes.c_void_p]
            lib.wlr_capturer_close.restype = None
            lib.wlr_capturer_grab.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.wlr_capturer_grab.restype = ctypes.c_int
            _WLR_LIB = lib
        except Exception as exc:  # noqa: BLE001
            log.warning("Persistent Wayland screencopy unavailable (%s); falling back to grim", exc)
            _WLR_LIB = None
        return _WLR_LIB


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
    """Fast capture backend returning raw frames (BGRA on mss / wlr_capture, BGR on grim)."""

    def __init__(self):
        self._wayland = _use_wayland_tools() or (_is_wayland_session() and _load_wlr_lib() is not None)
        self._sct = None
        self._tid: int | None = None
        self._wlr_handle: int | None = None
        self._wlr_tid: int | None = None
        self._wlr_disabled = False
        self._wlr_buf: np.ndarray | None = None
        self._prefetch_proc: subprocess.Popen | None = None
        self._prefetch_rect: Rect | None = None

    @property
    def is_wayland(self) -> bool:
        return self._wayland

    @property
    def uses_grim_subprocess(self) -> bool:
        """True only when Wayland capture is falling back to spawning `grim`."""
        return self._wayland and (self._wlr_disabled or _load_wlr_lib() is None)

    def _ensure_mss(self):
        import mss

        tid = threading.get_ident()
        if self._sct is None or self._tid != tid:
            self._close_mss()
            self._sct = mss.mss()
            self._tid = tid

    def _close_mss(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:  # noqa: BLE001
                pass
            self._sct = None
            self._tid = None

    def _close_wlr(self) -> None:
        if self._wlr_handle:
            lib = _load_wlr_lib()
            if lib is not None:
                try:
                    lib.wlr_capturer_close(ctypes.c_void_p(self._wlr_handle))
                except Exception:  # noqa: BLE001
                    pass
            self._wlr_handle = None
            self._wlr_tid = None

    def _grab_wlr(self, rect: Rect) -> np.ndarray | None:
        if self._wlr_disabled:
            return None
        lib = _load_wlr_lib()
        if lib is None:
            return None

        tid = threading.get_ident()
        if self._wlr_handle is None or self._wlr_tid != tid:
            self._close_wlr()
            handle = lib.wlr_capturer_open()
            if not handle:
                self._wlr_disabled = True
                log.warning("wlr_capturer_open failed; falling back to grim subprocess")
                return None
            self._wlr_handle = int(handle)
            self._wlr_tid = tid
            log.info("Persistent Wayland screencopy session opened")

        need_bytes = max(1, rect.w * rect.h * 4)
        if self._wlr_buf is None or self._wlr_buf.nbytes < need_bytes:
            self._wlr_buf = np.empty(need_bytes, dtype=np.uint8)

        out_w = ctypes.c_int32(0)
        out_h = ctypes.c_int32(0)
        for attempt in range(2):
            ptr = self._wlr_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            rc = lib.wlr_capturer_grab(
                ctypes.c_void_p(self._wlr_handle),
                int(rect.x),
                int(rect.y),
                int(rect.w),
                int(rect.h),
                ptr,
                self._wlr_buf.nbytes,
                ctypes.byref(out_w),
                ctypes.byref(out_h),
            )
            if rc == 0 and out_w.value > 0 and out_h.value > 0:
                total = int(out_w.value) * int(out_h.value) * 4
                # Return a fresh slice copy so the next grab into `_wlr_buf` cannot alias
                return self._wlr_buf[:total].reshape((int(out_h.value), int(out_w.value), 4)).copy()
            if rc == -3 and out_w.value > 0 and out_h.value > 0 and attempt == 0:
                # HiDPI / fractional scale output requested a larger pixel buffer
                self._wlr_buf = np.empty(int(out_w.value) * int(out_h.value) * 4, dtype=np.uint8)
                continue
            if rc == -2:
                # Multi-output boundary rect or unsupported pixel format -> fallback to grim for this rect
                return None
            # Protocol/connection error (-1): reopen once, then fall back to grim
            self._close_wlr()
            if attempt == 0:
                handle = lib.wlr_capturer_open()
                if handle:
                    self._wlr_handle = int(handle)
                    self._wlr_tid = tid
                    continue
            return None
        return None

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
        """Start an asynchronous `grim` grab ONLY when using the `grim` subprocess fallback."""
        if not self.uses_grim_subprocess or self._prefetch_proc is not None:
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
            frame = self._grab_wlr(rect)
            if frame is not None:
                self.cancel_prefetch()
                return frame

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
        self._close_wlr()
        self._close_mss()
