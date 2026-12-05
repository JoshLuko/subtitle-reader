# Raspberry Pi 5 / Wayland Tweaks & Diff Spec (vs. `JoshLuko/russian_v3`)

This document summarizes all local customizations made on top of upstream
`JoshLuko/russian_v3` (base commit `85f0b51`), tuned for a **Raspberry Pi 5
(4× Cortex-A76, wlroots Wayland / `labwc`, XWayland)** while preserving full
Windows compatibility.

---

## 1. Performance & Latency (Pi 5 / Wayland)

| Change | Files | Why / Impact |
| :--- | :--- | :--- |
| **Async 1-frame-ahead `grim` prefetch + SIMD BGR decode** | `core/capture.py`, `core/worker.py` | On Wayland, `grim` takes ~140–170 ms per grab. Starting `grim` asynchronously while MNN runs OCR overlaps capture with inference, and decoding PPM directly via `cv2.cvtColor(rgb, COLOR_RGB2BGR)` eliminates double strided copies. |
| **2-thread MNN FP16 + pixel-verified line recognition cache** | `core/ocr.py` | Uses `numThread = 2` (the Cortex-A76 cache/throughput sweet spot, ~2× faster than 1 or 4 threads while leaving 2 cores free) + 32-aligned border padding + strict pixel-verified per-line recognition caching across stationary and scrolled-up rolling subtitle lines (`~130–200 ms` rolling updates vs. `430–600 ms`, zero accuracy loss). |
| **Skip unused `onnxruntime` preload on ARM** | `core/preload.py` | When `MNN` is installed on ARM/aarch64, skips pre-importing `onnxruntime` (faster launch, ~95 MB less initial RAM, eliminates `/sys/class/drm` warning). |
| **Wayland-aware idle cadence & smarter confirm** | `core/worker.py`, `core/capture.py` | Replaces zero-sleep `grim` spinning with calm idle pauses (`50 ms` held / `90 ms` empty), `0 ms` delay during active speech, and confirms only when OCR is actually uncertain (no wasted double-OCR on 95%+ confident proper nouns). |
| **Faster, deadlock-free `ChangeGate`** | `core/gate.py` | Lowers internal edge working height (`96 → 64 px`) and switches `float32` `cv2.blur` to `uint8` `cv2.boxFilter` (~1–1.6 ms/frame). Uses symmetric `edge_iou < 0.84` + `1.0 s` refresh whenever `_ref_had_text=False` so textured video backgrounds never deadlock new subtitles, plus `new_band` detection when 1-line captions expand to 2 lines (`hold_recall=0.84`, `growth_cols=5`, `max_hold_s=1.8`). |
| **Async background dictionary writer** | `core/worker.py` | Offloads SQLite writes and `pymorphy3` lexeme form expansion onto a dedicated `dict-writer` daemon thread (`dict_changed` signal) so transcript display never blocks on DB commits. |

---

## 2. Rolling Caption Deduplication & Live Self-Healing

| Change | Files | Why / Impact |
| :--- | :--- | :--- |
| **`SubtitleStream` (new)** | `core/stream.py`, `core/worker.py` | Replaces 2-frame snapshot comparison with a 28-word rolling fuzzy DP tail aligner + Draft/Commit model. Preserves visual screen line breaks (`\n`) even on short 2-line captions, eliminates YouTube word-by-word scrolling duplicates, self-heals messy words strictly in the active 4-word tail (`Каж→Каждый`, `зоб→заботится`, `псалог→псалом-ответ.`, `роворим→говорим`), requires `>= 2` matched words to link lines (preventing 1-word subtitle gluing or mid-sentence punctuation mutation), resets memory after ≥1.0 s blank screen ("Who's on First"), and passes standalone numbers/decimals (`5`, `-3,3`, `100%`). |
| **OCR & script cleanup rules** | `core/rules.py`, `core/ocr.py` | Preserves all-caps ASCII acronyms & English brands (`AGI`, `MCP`, `CPU`, `Gemini`) instead of force-mapping them to obscure Russian words (`АДИ`, `МСР`); fixes seam-duplicated split words (`друг Гом → другом`), trailing glued `и` (`несовершенностии → несовершенности и`), split hyphens (`Во -первых → Во-первых`), stray unpaired edge brackets/parens (`По]`, `(различных`), stray leading dots/commas, and isolated 1-char non-word specks without dropping digits. |

---

## 3. Surgical Static Logo Suppression

| Change | Files | Why / Impact |
| :--- | :--- | :--- |
| **Text-guided `StaticPixelSuppressor` (new)** | `core/static_mask.py`, `core/static.py`, `core/worker.py` | Fixes `StaticFilter` track expiry on 4–5 s block subtitles (`TRACK_GRACE_S: 1.5 → 7.0 s`, `STATIC_S: 8 → 10 s`). Once `StaticFilter` confirms a real non-sentence static text logo, `StaticPixelSuppressor` snapshots ONLY that tight box and precomputes a smooth Telea-inpainted fill (`cv2.inpaint`). On future frames, exposed pixels matching the logo are dissolved before DBNet runs (preventing logo+subtitle merging), while subtitles passing over the logo diverge and pass through 100% untouched. Zero blind locks on static video backgrounds. |

---

## 4. Dictionary Coverage & UI Polish

| Change | Files | Why / Impact |
| :--- | :--- | :--- |
| **Expanded definitions, homograph overrides & DB self-healing** | `core/glossary.py`, `core/rules.py`, `core/dictionary.py` | Lets `_SUPPLEMENTAL_GLOSSES` override mis-glossed OpenRussian homographs (`ага`, `стать`, `тут`, `уж`, `есть`, `всё`/`все`, `подать`, `блин`, `говорить`, etc.), deduplicates stuttered TSV glosses, drops `/usr/share/dict/words` (`Ara.→Ага.`), protects URLs (`.com` from `.сом`), memoizes `lemmatize()` with `Abbr`/`Arch`/surname guards, POS-gates prefix linking, and adds a one-time `PRAGMA user_version = 2` SQLite self-healing migration. |
| **`Defined Only` dictionary filter** | `ui/dict_panel.py`, `ui/window.py` | Adds a persistent **Defined Only** toolbar toggle (on by default, saved in `settings.json`) to hide legacy OCR typos and untranslated proper nouns, with hidden counts shown in the status bar. |
| **Wayland overlay & targeting fixes** | `ui/area_tint.py`, `ui/controls.py` | Uses `Qt.X11BypassWindowManagerHint` on Linux + explicit geometry re-apply in `showEvent()` so `labwc` doesn't jump/reposition the targeting box on click-away. Draws the overlay border strictly *outside* the captured rect on Wayland so `grim` never feeds border edges into `ChangeGate`. Adds hold-to-repeat (`setAutoRepeat`) on the 15 px D-pad and stops focus-out from submitting unmodified `X/Y/W/H` fields. |
| **Transcript ergonomics** | `ui/transcript.py`, `ui/window.py` | Uses `DejaVu Sans` on Linux, raises `MAX_ENTRIES` (`600 → 2000`), adds a toolbar **Clear** button for switching videos, and adds **right-click on any entry** to copy just that subtitle block to the clipboard. |

---

## 5. Companion Browser Extension (`yt-block-subs/`)

- **`yt-block-subs/manifest.json` & `yt-block-subs/block_subs.js` (new):** Optional Manifest V3 unpacked Chromium extension that intercepts YouTube's `/api/timedtext?...fmt=json3` responses and strips `tOffsetMs` / `aAppend` / `wWinId` so auto-generated YouTube captions render as clean static blocks instead of rolling word-by-word.
- Load via `chrome://extensions` → **Developer mode** ON → **Load unpacked** → `/home/josh/russian_v3/yt-block-subs`.

---

## 6. Recommended Real-World Setup Notes

- **YouTube subtitle styling:** Setting subtitle background opacity to **100%** (solid black or solid white with high-contrast text) and **75% font size** lets you shrink the target box tightly (e.g. `~700 × 65 px`), cutting OCR latency to **~120–320 ms** at `98–100%` accuracy on single-threaded MNN.
- **Desktop launcher:** `/home/josh/Desktop/SubtitleReaderRU.desktop` launches `/home/josh/russian_v3/run.sh` (`chmod +x`), using `.venv` (`--system-site-packages` for Debian `python3-pyqt5` + `MNN 3.6.2`) and existing `~/.local/share/russian-subtitles/dictionary.sqlite`.
- **Verification:** Run `.venv/bin/python tests/test_core.py` (includes regression coverage for `SubtitleStream`, numbers, English acronyms, supplemental/morphological glosses, and surgical pixel suppression).
