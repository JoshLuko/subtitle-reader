"""Russian Subtitle Reader v3 — entry point.

Native ML dependencies (numpy, cv2, onnxruntime) MUST be imported via
`core.preload` before PyQt5 initializes.
"""

from __future__ import annotations

from core import preload  # noqa: F401  MUST precede PyQt5

import json
import logging
import os
import signal
import sys
import time

preload.enable_dpi_awareness()

from PyQt5.QtWidgets import QApplication

from core.capture import pick_monitors
from core.dictionary import PersonalDictionary, default_data_dir
from core.region import RegionManager
from core.worker import PipelineWorker
from core.zh.dictionary import ChineseDictionary
from ui.area_tint import AreaTintOverlay
from ui.window import MainWindow


def _state_dir() -> str:
    if sys.platform.startswith("win"):
        return default_data_dir()
    return os.path.join(
        os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"),
        "russian-subtitles",
    )


def _ensure_single_instance(log_dir: str) -> None:
    """Stop any stale prior russian_v3 instance before opening session.log."""
    os.makedirs(log_dir, exist_ok=True)
    pid_path = os.path.join(log_dir, "app.pid")
    my_pid = os.getpid()
    if not sys.platform.startswith("win") and os.path.isfile(pid_path):
        try:
            with open(pid_path, encoding="utf-8") as f:
                old_pid = int(f.read().strip())
            if old_pid > 1 and old_pid != my_pid:
                cmdline_path = f"/proc/{old_pid}/cmdline"
                if os.path.isfile(cmdline_path):
                    with open(cmdline_path, "rb") as cf:
                        cmd = cf.read().decode("utf-8", errors="ignore")
                    if "main.py" in cmd:
                        os.kill(old_pid, signal.SIGTERM)
                        for _ in range(25):
                            if not os.path.exists(f"/proc/{old_pid}"):
                                break
                            time.sleep(0.05)
        except Exception:  # noqa: BLE001
            pass
    try:
        with open(pid_path, "w", encoding="utf-8") as f:
            f.write(str(my_pid))
    except Exception:  # noqa: BLE001
        pass


def _setup_logging() -> str:
    log_dir = _state_dir()
    _ensure_single_instance(log_dir)
    log_path = os.path.join(log_dir, "session.log")
    logging.basicConfig(
        filename=log_path,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    # Synced per-session ticker diagnostics log (same ms clock as session.log, reset on launch)
    diag_logger = logging.getLogger("russian_v3.diag")
    diag_logger.setLevel(logging.INFO)
    diag_logger.propagate = False
    for h in list(diag_logger.handlers):
        diag_logger.removeHandler(h)
        h.close()
    dh = logging.FileHandler(os.path.join(log_dir, "diagnostics.log"), mode="w", encoding="utf-8")
    dh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    diag_logger.addHandler(dh)
    return log_path


def main() -> int:
    _setup_logging()
    app = QApplication(sys.argv)
    app.setApplicationName("Subtitle Reader")

    video_mon, reader_mon = pick_monitors()
    data_dir = default_data_dir()
    settings_path = os.path.join(data_dir, "settings.json")

    lang = "ru"
    if os.path.isfile(settings_path):
        try:
            with open(settings_path, encoding="utf-8") as f:
                if json.load(f).get("language") == "zh":
                    lang = "zh"
        except Exception:  # noqa: BLE001
            pass
    region_mgr = RegionManager(video_mon.rect, settings_path=settings_path)
    dictionary = ChineseDictionary() if lang == "zh" else PersonalDictionary()
    worker = PipelineWorker(region_mgr, dictionary, lang=lang)
    tint = AreaTintOverlay(region_mgr.current_rect)
    win = MainWindow(worker, dictionary, tint, region_mgr.current_rect, settings_path=settings_path)

    if reader_mon is not None:
        r = reader_mon.rect
        win.setGeometry(
            r.x + 30,
            r.y + 30,
            min(win.width(), max(600, r.w - 60)),
            min(win.height(), max(500, r.h - 90)),
        )

    win.show()
    worker.start()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
