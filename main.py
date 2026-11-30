"""Russian Subtitle Reader v3 — entry point.

Native ML dependencies (numpy, cv2, onnxruntime) MUST be imported via
`core.preload` before PyQt5 initializes.
"""

from __future__ import annotations

from core import preload  # noqa: F401  MUST precede PyQt5

import logging
import os
import sys

preload.enable_dpi_awareness()

from PyQt5.QtWidgets import QApplication

from core.capture import pick_monitors
from core.dictionary import PersonalDictionary, default_data_dir
from core.region import RegionManager
from core.worker import PipelineWorker
from ui.area_tint import AreaTintOverlay
from ui.window import MainWindow


def _setup_logging() -> str:
    if sys.platform.startswith("win"):
        log_dir = default_data_dir()
    else:
        log_dir = os.path.join(
            os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"),
            "russian-subtitles",
        )
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "session.log")
    logging.basicConfig(
        filename=log_path,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    return log_path


def main() -> int:
    _setup_logging()
    app = QApplication(sys.argv)
    app.setApplicationName("Russian Subtitles v3")

    video_mon, reader_mon = pick_monitors()
    data_dir = default_data_dir()
    settings_path = os.path.join(data_dir, "settings.json")

    region_mgr = RegionManager(video_mon.rect, settings_path=settings_path)
    dictionary = PersonalDictionary()
    worker = PipelineWorker(region_mgr, dictionary)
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
