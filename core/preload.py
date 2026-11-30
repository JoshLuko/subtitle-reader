"""Native library import order and Windows DPI awareness.

Import this module BEFORE PyQt5 everywhere. On Windows, loading PyQt5 before
onnxruntime can trigger a DLL initialization crash. Also locks OpenCV to a
single thread so small subtitle strips do not wake 16 cores every poll cycle.
"""

from __future__ import annotations

import sys

PREIMPORT_ERRORS: list[str] = []

for _mod in ("numpy", "cv2", "onnxruntime"):
    try:
        __import__(_mod)
    except Exception as _exc:  # noqa: BLE001
        PREIMPORT_ERRORS.append(f"{_mod}: {_exc}")
del _mod

try:
    import cv2 as _cv2

    _cv2.setNumThreads(1)
    del _cv2
except Exception:  # noqa: BLE001
    pass


def enable_dpi_awareness() -> bool:
    """Use physical pixels on Windows so capture coords match Qt geometry 1:1."""
    if not sys.platform.startswith("win"):
        return True
    try:
        import ctypes

        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
        return True
    except Exception:  # noqa: BLE001
        return False
