"""PP-OCRv5 mobile detection + East-Slavic (eslav) recognition via RapidOCR.

Automatically picks the fastest backend for the current platform:
  - ARM / Linux with MNN installed (e.g. Raspberry Pi 5): MNN FP16, 2 threads.
  - Windows / x86_64: ONNX Runtime with spin-waiting disabled inside RapidOCR's
    OrtInferSession._init_sess_opts (0% idle burn, inter_op=1, intra_op<=4).

DBNet thresholds are tuned for real-world semi-transparent / bright-background
subtitles (`box_thresh=0.35`, `thresh=0.25`, `unclip_ratio=1.8`) so bright
stage lighting does not drop half-lit subtitle words or clip first letters.
"""

from __future__ import annotations

import math
import os
import platform

import cv2
import numpy as np

from .static import OcrBox
from .style import box_style


_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(_HERE), "models", "ocr")


def _quiet_onnx_spinning() -> None:
    """Disable onnxruntime thread busy-spinning inside RapidOCR's OrtInferSession."""
    try:
        from rapidocr.inference_engine.onnxruntime import main as ort_mod

        cls = ort_mod.OrtInferSession
        if getattr(cls, "_v3_quiet_patched", False):
            return
        orig = cls._init_sess_opts

        def _init_sess_opts(cfg):
            opts = orig(cfg)
            try:
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
                opts.inter_op_num_threads = 1
                opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 4) // 2))
            except Exception:  # noqa: BLE001
                pass
            return opts

        cls._init_sess_opts = staticmethod(_init_sess_opts)
        cls._v3_quiet_patched = True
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


def _poly_geometry(poly) -> tuple[float, float, float, float, float, float]:
    """Return (x0, y0, x1, y1, font_h, tilt_deg) in unpadded coords from a 4-pt DBNet quad."""
    arr = np.asarray(poly, dtype=np.float32)
    x0 = float(arr[:, 0].min())
    y0 = float(arr[:, 1].min())
    x1 = float(arr[:, 0].max())
    y1 = float(arr[:, 1].max())
    if arr.shape == (4, 2):
        # RapidOCR order: [top-left, top-right, bottom-right, bottom-left]
        hl = float(math.hypot(arr[3, 0] - arr[0, 0], arr[3, 1] - arr[0, 1]))
        hr = float(math.hypot(arr[2, 0] - arr[1, 0], arr[2, 1] - arr[1, 1]))
        font_h = 0.5 * (hl + hr)
        dx = float((arr[1, 0] - arr[0, 0]) + (arr[2, 0] - arr[3, 0]))
        dy = float((arr[1, 1] - arr[0, 1]) + (arr[2, 1] - arr[3, 1]))
        tilt_deg = math.degrees(math.atan2(abs(dy), max(1e-3, abs(dx))))
    else:
        font_h = max(0.0, y1 - y0)
        tilt_deg = 0.0
    return x0, y0, x1, y1, font_h, tilt_deg


def _measure_ink_height(
    gray_full: np.ndarray, ix0: int, iy0: int, ix1: int, iy1: int, fallback_h: float
) -> float:
    """Measure true vertical glyph-ink span inside a box, immune to DBNet unclip padding."""
    patch = gray_full[iy0:iy1, ix0:ix1]
    ph, pw = patch.shape[:2]
    if ph < 8 or pw < 6:
        return fallback_h
    row_grad = np.abs(np.diff(patch.astype(np.int16), axis=1))
    row_edges = (row_grad > 42).sum(axis=1)
    # Subtract top/bottom border background edges (e.g. a vertical background line)
    base = int(min(row_edges[0], row_edges[-1]))
    net = np.maximum(0, row_edges - base)
    peak = int(net.max())
    if peak < 3:
        return fallback_h
    active = np.flatnonzero(net >= max(2, int(round(peak * 0.20))))
    if active.size < 4:
        return fallback_h
    # Trust the measured glyph span: detector boxes around captions with a solid
    # background can be ~3x the text height, so the box is never a valid substitute.
    return float(active[-1] - active[0] + 1)


class OcrEngine:
    """Lazy-loaded RapidOCR PP-OCRv5 eslav engine with pixel-verified line caching."""

    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR, min_score: float = 0.48, lang: str = "ru"):
        self.model_dir = model_dir
        self.min_score = min_score
        self.lang = lang
        self._ocr = None
        self._map_boxes = None
        self.backend_name = "unloaded"
        # Cached line crops from previous frame:
        # (ix0, iy0, ix1, iy1, gray_patch, txt, score, char_confs)
        self._prev_lines: list[
            tuple[int, int, int, int, np.ndarray, str, float, tuple[float, ...]]
        ] = []
        self._prev_shape: tuple[int, int] | None = None

    def reset_cache(self) -> None:
        self._prev_lines.clear()
        self._prev_shape = None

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
            "Global.text_score": self.min_score,
            "Global.return_word_box": True,
            "Det.engine_type": engine_type,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE,
            "Det.limit_type": "max",
            "Det.limit_side_len": 1024,
            "Det.thresh": 0.28,
            "Det.box_thresh": 0.45,
            "Det.unclip_ratio": 1.65,
            "Rec.engine_type": engine_type,
            "Rec.lang_type": LangRec.CH if self.lang == "zh" else LangRec.ESLAV,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.rec_batch_num": 1,
        }
        if not use_mnn:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = max(
                1, min(4, (os.cpu_count() or 4) // 2)
            )
            params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1

        try:
            ocr = RapidOCR(params={**params, "Global.model_root_dir": self.model_dir})
        except ValueError:
            ocr = RapidOCR(params=params)

        if use_mnn:
            # 2 threads is the Cortex-A76 MNN sweet spot (~2x faster Det/Rec than 1 or 4 threads
            # while leaving 2 cores free for browser + compositor, with zero spin when idle).
            try:
                stages = (
                    getattr(ocr, "text_det", None) or ocr._load_det_model(),
                    getattr(ocr, "text_rec", None) or ocr._load_rec_model(),
                )
                for stage in stages:
                    if stage is None:
                        continue
                    sess = stage.session
                    sess.session = sess.interpreter.createSession(
                        {"numThread": 2, "precision": "low", "backend": "CPU"}
                    )
                    sess.input_tensor = sess.interpreter.getSessionInput(sess.session)
            except Exception:  # noqa: BLE001
                pass

        try:
            from rapidocr.main import map_boxes_to_original

            self._map_boxes = map_boxes_to_original
        except Exception:  # noqa: BLE001
            self._map_boxes = None

        self._ocr = ocr
        self.backend_name = "MNN-FP16" if use_mnn else "ONNX-CPU"

    @staticmethod
    def _strip_with_confs(
        raw_txt: str, raw_confs: list[float] | tuple[float, ...] | None
    ) -> tuple[str, tuple[float, ...]]:
        text = raw_txt.strip()
        if not text or not raw_confs or len(raw_confs) != len(raw_txt):
            return text, ()
        l_trim = len(raw_txt) - len(raw_txt.lstrip())
        return text, tuple(float(c) for c in raw_confs[l_trim : l_trim + len(text)])

    def _match_cached_line(
        self,
        gray_full: np.ndarray,
        ix0: int,
        iy0: int,
        ix1: int,
        iy1: int,
    ) -> tuple[int, int, int, int, np.ndarray, str, float, tuple[float, ...]] | None:
        """Check if a detected line box is pixel-identical (in place or scrolled vertically)."""
        if not self._prev_lines:
            return None
        h = gray_full.shape[0]
        bw, bh = ix1 - ix0, iy1 - iy0
        for px0, py0, px1, py1, pgray, ptxt, psc, pconfs in self._prev_lines:
            pw, ph = px1 - px0, py1 - py0
            if abs(ix0 - px0) > 6 or abs(bw - pw) > 6 or abs(bh - ph) > 5:
                continue
            cand_ys = (
                (py0,)
                if abs(iy0 - py0) <= 5
                else (iy0, iy0 - 1, iy0 + 1, iy0 - 2, iy0 + 2, iy0 - 3, iy0 + 3)
            )
            for cy0 in cand_ys:
                cy1 = cy0 + ph
                if cy0 < 0 or cy1 > h:
                    continue
                cur_slice = gray_full[cy0:cy1, px0:px1]
                if cur_slice.shape != pgray.shape:
                    continue
                diff = cv2.absdiff(cur_slice, pgray)
                # Strict pixel gate: even a single added period/comma (>4 changed pixels)
                # forces a fresh Rec pass so punctuation/typos are never frozen.
                if float(diff.mean()) < 2.0 and int(np.count_nonzero(diff > 32)) <= 4:
                    return (px0, cy0, px1, cy1, cur_slice.copy(), ptxt, psc, pconfs)
        return None

    def read(self, bgr: np.ndarray) -> list[OcrBox]:
        """Run detection + East-Slavic recognition on a BGR crop.

        Pads the crop with a neutral border aligned up to a multiple of 32 so
        DBNet never squishes tight subtitle boxes, and reuses recognition results
        for detected lines whose underlying pixels have not changed since the
        previous frame (stationary top lines and scrolled-up rolling lines).
        """
        self.load()
        h, w = bgr.shape[:2]
        if self._prev_shape != (h, w):
            self._prev_lines.clear()
            self._prev_shape = (h, w)

        pad = 28
        pad_b = pad + (32 - (h + 2 * pad) % 32) % 32
        pad_r = pad + (32 - (w + 2 * pad) % 32) % 32
        padded = cv2.copyMakeBorder(
            bgr, pad, pad_b, pad, pad_r, cv2.BORDER_CONSTANT, value=(40, 40, 40)
        )

        ocr = self._ocr
        if self._map_boxes is not None and hasattr(ocr, "detect_and_crop") and hasattr(ocr, "recognize_txt"):
            ori_img = ocr.load_img(padded)
            img, op_record = ocr.preprocess_img(ori_img)
            try:
                cropped_list, det_res = ocr.detect_and_crop(img, op_record)
            except Exception:  # noqa: BLE001
                cropped_list, det_res = [], None
            if not cropped_list or det_res is None or det_res.boxes is None:
                self._prev_lines.clear()
                return []

            boxes = self._map_boxes(det_res.boxes, op_record, padded.shape[0], padded.shape[1])
            gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            n = len(cropped_list)
            txts: list[str] = [""] * n
            scores: list[float] = [0.0] * n
            confs_per_box: list[tuple[float, ...]] = [()] * n
            raw_coords: list[tuple[float, float, float, float, float, float]] = []
            miss_idx: list[int] = []
            miss_meta: list[tuple[int, int, int, int]] = []
            miss_crops: list[np.ndarray] = []
            next_cache: list[
                tuple[int, int, int, int, np.ndarray, str, float, tuple[float, ...]] | None
            ] = [None] * n

            for idx, poly in enumerate(boxes):
                px0, py0, px1, py1, font_h, tilt_deg = _poly_geometry(poly)
                x0 = max(0.0, px0 - pad)
                y0 = max(0.0, py0 - pad)
                x1 = min(float(w), px1 - pad)
                y1 = min(float(h), py1 - pad)
                ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
                ix1, iy1 = min(w, int(round(x1))), min(h, int(round(y1)))
                if ix1 - ix0 < 4 or iy1 - iy0 < 4:
                    raw_coords.append((x0, y0, x1, y1, font_h, tilt_deg))
                    continue
                ink_h = _measure_ink_height(gray_full, ix0, iy0, ix1, iy1, font_h)
                raw_coords.append((x0, y0, x1, y1, ink_h, tilt_deg))

                hit = self._match_cached_line(gray_full, ix0, iy0, ix1, iy1)
                if hit is not None:
                    txts[idx] = hit[5]
                    scores[idx] = hit[6]
                    confs_per_box[idx] = hit[7]
                    next_cache[idx] = hit
                else:
                    miss_idx.append(idx)
                    miss_meta.append((ix0, iy0, ix1, iy1))
                    miss_crops.append(cropped_list[idx])

            if miss_crops:
                try:
                    rec_res = ocr.recognize_txt(miss_crops)
                    w_infos = getattr(rec_res, "word_results", None) or [None] * len(miss_idx)
                    for idx, (ix0, iy0, ix1, iy1), r_tx, r_sc, w_info in zip(
                        miss_idx, miss_meta, rec_res.txts, rec_res.scores, w_infos
                    ):
                        t_str = str(r_tx)
                        s_val = float(r_sc)
                        raw_c = getattr(w_info, "confs", None) if w_info is not None else None
                        c_tup = (
                            tuple(float(c) for c in raw_c)
                            if raw_c is not None and len(raw_c) == len(t_str)
                            else ()
                        )
                        txts[idx] = t_str
                        scores[idx] = s_val
                        confs_per_box[idx] = c_tup
                        next_cache[idx] = (
                            ix0,
                            iy0,
                            ix1,
                            iy1,
                            gray_full[iy0:iy1, ix0:ix1].copy(),
                            t_str,
                            s_val,
                            c_tup,
                        )
                except Exception:  # noqa: BLE001
                    self._prev_lines.clear()
                    return []

            self._prev_lines = [entry for entry in next_cache if entry is not None][-8:]

            out: list[OcrBox] = []
            for (x0, y0, x1, y1, font_h, tilt_deg), tx, sc, raw_c in zip(
                raw_coords, txts, scores, confs_per_box
            ):
                score = float(sc)
                text, char_confs = self._strip_with_confs(tx, raw_c)
                if not text or score < self.min_score or x1 <= x0 or y1 <= y0:
                    continue
                if (
                    len(text) == 1
                    and score < 0.65
                    and not text.isdigit()
                    and text not in {"—", "-"}
                ):
                    continue
                st = box_style(
                    bgr, max(0, int(round(x0))), max(0, int(round(y0))),
                    min(w, int(round(x1))), min(h, int(round(y1))),
                )
                # Glyph-baseline tilt for alphabetic scripts; hanzi split into radicals
                # with uneven bottoms, so Chinese keeps the DBNet quad angle.
                if st.tilt is not None and self.lang != "zh":
                    tilt_deg = st.tilt
                out.append(
                    OcrBox(
                        x0=x0,
                        y0=y0,
                        x1=x1,
                        y1=y1,
                        text=text,
                        score=score,
                        font_h=font_h,
                        tilt_deg=tilt_deg,
                        style=st,
                        char_confs=char_confs,
                    )
                )
            return out

        res = ocr(padded)
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        scores = getattr(res, "scores", None)
        if boxes is None or txts is None or scores is None:
            return []
        w_infos = getattr(res, "word_results", None) or [None] * len(txts)

        gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        out = []
        for poly, tx, sc, w_info in zip(boxes, txts, scores, w_infos):
            score = float(sc)
            raw_c = getattr(w_info, "confs", None) if w_info is not None else None
            text, char_confs = self._strip_with_confs(str(tx), raw_c)
            if not text or score < self.min_score:
                continue
            if (
                len(text) == 1
                and score < 0.65
                and not text.isdigit()
                and text not in {"—", "-"}
            ):
                continue
            px0, py0, px1, py1, font_h, tilt_deg = _poly_geometry(poly)
            x0 = max(0.0, px0 - pad)
            y0 = max(0.0, py0 - pad)
            x1 = min(float(w), px1 - pad)
            y1 = min(float(h), py1 - pad)
            if x1 <= x0 or y1 <= y0:
                continue
            ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
            ix1, iy1 = min(w, int(round(x1))), min(h, int(round(y1)))
            ink_h = _measure_ink_height(gray_full, ix0, iy0, ix1, iy1, font_h)
            st = box_style(bgr, ix0, iy0, ix1, iy1)
            if st.tilt is not None and self.lang != "zh":
                tilt_deg = st.tilt
            out.append(
                OcrBox(
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    text=text,
                    score=score,
                    font_h=ink_h,
                    tilt_deg=tilt_deg,
                    style=st,
                    char_confs=char_confs,
                )
            )
        return out
