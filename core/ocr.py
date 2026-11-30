"""PP-OCRv5 mobile detection + East-Slavic (eslav) recognition via RapidOCR.

Automatically picks the fastest backend for the current platform:
  - ARM / Linux with MNN installed (e.g. Raspberry Pi 5): MNN FP16, 2 threads.
  - Windows / x86_64: ONNX Runtime with spin-waiting disabled (0% idle burn,
    inter_op_num_threads=1, bounded intra_op_num_threads).
"""

from __future__ import annotations

import os
import platform

import numpy as np

from .static import OcrBox


_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(_HERE), "models", "ocr")


def _quiet_onnx_spinning() -> None:
    """Disable onnxruntime thread busy-spinning between subtitle reads."""
    try:
        import onnxruntime as ort

        orig = ort.InferenceSession.__init__
        if getattr(orig, "_v3_quiet", False):
            return

        def _wrapped(self, *args, **kwargs):
            opts = kwargs.get("sess_options")
            if opts is None and len(args) >= 2:
                opts = args[1]
            if opts is None:
                opts = ort.SessionOptions()
                kwargs["sess_options"] = opts
            try:
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
                opts.inter_op_num_threads = 1
                opts.intra_op_num_threads = max(1, min(6, (os.cpu_count() or 4) // 2))
            except Exception:  # noqa: BLE001
                pass
            return orig(self, *args, **kwargs)

        _wrapped._v3_quiet = True  # type: ignore[attr-defined]
        ort.InferenceSession.__init__ = _wrapped
    except Exception:  # noqa: BLE001
        pass


def _prefer_mnn() -> bool:
    arch = platform.machine().lower()
    if "arm" not in arch and "aarch64" not in arch:
        return False
    try:
        import importlib.util

        return importlib.util.find_spec("MNN") is not None
    except Exception:  # noqa: BLE001
        return False


class OcrEngine:
    """Lazy-loaded RapidOCR PP-OCRv5 eslav engine."""

    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR, min_score: float = 0.50):
        self.model_dir = model_dir
        self.min_score = min_score
        self._ocr = None
        self.backend_name = "unloaded"

    def load(self) -> None:
        if self._ocr is not None:
            return
        os.makedirs(self.model_dir, exist_ok=True)
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import EngineType, LangRec, ModelType, OCRVersion

        use_mnn = _prefer_mnn()
        engine_type = EngineType.MNN if use_mnn else EngineType.ONNXRUNTIME
        if not use_mnn:
            _quiet_onnx_spinning()

        params = {
            "Global.use_cls": False,
            "Global.log_level": "error",
            "Det.engine_type": engine_type,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE,
            "Det.limit_type": "max",
            "Det.limit_side_len": 960,
            "Rec.engine_type": engine_type,
            "Rec.lang_type": LangRec.ESLAV,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
        if not use_mnn:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = max(
                1, min(6, (os.cpu_count() or 4) // 2)
            )
            params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1

        try:
            ocr = RapidOCR(params={**params, "Global.model_root_dir": self.model_dir})
        except ValueError:
            # Older rapidocr releases store models under rapidocr's package cache dir
            ocr = RapidOCR(params=params)

        if use_mnn:
            try:
                for stage in (ocr._load_det_model(), ocr._load_rec_model()):
                    sess = stage.session
                    sess.session = sess.interpreter.createSession(
                        {"numThread": 2, "precision": "low", "backend": "CPU"}
                    )
                    sess.input_tensor = sess.interpreter.getSessionInput(sess.session)
            except Exception:  # noqa: BLE001
                pass

        self._ocr = ocr
        self.backend_name = "MNN-FP16" if use_mnn else "ONNX-CPU"

    def read(self, bgr: np.ndarray) -> list[OcrBox]:
        """Run detection + East-Slavic recognition on a BGR crop."""
        self.load()
        res = self._ocr(bgr)
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        scores = getattr(res, "scores", None)
        if boxes is None or txts is None or scores is None:
            return []

        out: list[OcrBox] = []
        for poly, tx, sc in zip(boxes, txts, scores):
            score = float(sc)
            text = str(tx).strip()
            if not text or score < self.min_score:
                continue
            arr = np.asarray(poly, dtype=np.float32)
            out.append(
                OcrBox(
                    x0=float(arr[:, 0].min()),
                    y0=float(arr[:, 1].min()),
                    x1=float(arr[:, 0].max()),
                    y1=float(arr[:, 1].max()),
                    text=text,
                    score=score,
                )
            )
        return out
