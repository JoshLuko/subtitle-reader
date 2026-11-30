"""Windowed Windows launcher — no console window, crash.log + dialog on fatal error."""

from __future__ import annotations

import datetime
import os
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "crash.log")
sys.path.insert(0, HERE)


def _suppress_child_consoles() -> None:
    if not sys.platform.startswith("win"):
        return
    CREATE_NO_WINDOW = 0x08000000
    orig = subprocess.Popen.__init__

    def patched(self, *args, **kwargs):
        if not kwargs.get("creationflags"):
            kwargs["creationflags"] = CREATE_NO_WINDOW
        return orig(self, *args, **kwargs)

    subprocess.Popen.__init__ = patched


_suppress_child_consoles()


def _write_log(text: str) -> None:
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"\n===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
            f.write(text)
    except Exception:  # noqa: BLE001
        pass


def _show_error(title: str, body: str) -> None:
    try:
        from PyQt5.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv)
        box = QMessageBox()
        box.setIcon(QMessageBox.Critical)
        box.setWindowTitle(title)
        box.setText(body.strip().splitlines()[-1][:300] if body.strip() else title)
        box.setDetailedText(body)
        box.setInformativeText(f"Full traceback written to:\n{LOG}")
        box.exec_()
    except Exception:  # noqa: BLE001
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, f"{body[-1200:]}\n\nLog: {LOG}", title, 0x10)
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    try:
        from main import main as run

        return int(run() or 0)
    except SystemExit as exc:
        return int(exc.code or 0)
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        _write_log(tb)
        _show_error("Russian Subtitles v3 — error", tb)
        return 1


if __name__ == "__main__":
    sys.exit(main())
