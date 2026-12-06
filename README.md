# Subtitle Reader (Russian + Mandarin)

Fast, low-CPU Russian and Mandarin subtitle OCR transcriber with **offline Interlinear Definitions** and a SQLite **Personal Dictionary** (Known vs. Unknown word families). Nothing is painted on the video screen during normal watching.

Runs cross-platform on **Windows** (`mss` + ONNX Runtime with spin-wait disabled) and **Linux / Raspberry Pi 5 Wayland** (`grim` + `wlr-randr` + MNN FP16 when installed).

## Highlights

- **Fast reveal → transcript:** Single-pass sub-millisecond edge/pixel change gate skips OCR while a subtitle holds or the screen is quiet (~0% idle burn, zero backlog when a new subtitle appears).
- **Adaptive Hotspot + 3-Line Guard Strip:** Learns the tight subtitle zone from confirmed non-static Cyrillic detections (excluding outer edges/logos) while watching a thin upper guard strip so sudden 3-line YouTube bursts expand upward on the same cycle without clipping.
- **Manual Precision Targeting:** Click **Show area** to reveal `X`, `Y`, `W`, `H` text inputs, a **15 px/click directional pad** (`▲ ▼ ◀ ▶`) for the top-left corner, and an **Auto Hotspot** reset button.
- **Interlinear Definitions (Transcript Toolbar Toggle):** Bundled 45,600+ lemma offline Russian→English glossary (distilled from OpenRussian, `ё`/`е`-folded, zero neural MT). Toggle **Interlinear Definitions** to display crisp 1–3 word definitions directly underneath **Unknown** words inside the transcript; click any word to toggle Known/Unknown live.
- **Mandarin Chinese Mode (RU/ZH toggle):** Offline CC-CEDICT glossary (~121k entries) shows `pinyin · gloss` under unknown words, with a separate `dictionary_zh.sqlite`. Short glosses are compressed to one sense of ≤18 characters (hover still shows the full definition):
  - ~130-word spoken-Mandarin override table for particles, pronouns and polyphones (`是 → is`, `了 → (done)`, `着 → zhe · -ing`, `吗 → ma · ?`)
  - `(...)` notes removed before splitting senses (`one-stop (service, shop etc) → one-stop`); leading `to ` / `lit. ` dropped, `not to X → not X`
  - `form of` / `variant of` / `surname` / `see` / `used in` / `abbr.` / `CL:` senses skipped; variants borrow their target word's gloss (`X|Y` forms, up to 2 hops)
  - Word-boundary cut that never ends on a dangling `a` / `of` / `the`; note-only senses kept as `(ape)`
  - Compression runs lazily on first lookup per word, so loading the glossary takes ~1.2 s instead of ~3.2 s
- **Deterministic Error & Duplicate Suppression:**
  - Russian orthography laws (`3наю→Знаю`, `6ыло→было`, `жы→жи`, `ьыл→был`)
  - Evidence-based Cyrillic/Latin homoglyph & Ukrainian-letter repair with line-context prior and bundled 20k English wordlist
  - 1-edit intra-Cyrillic visual-confusion repair (unknown words only)
  - Glued-preposition splitting (`вдоме→в доме`, `незнаю→не знаю`), split-word fusing (`пр ивет→привет`), and cross-line hyphen stitching
  - Rolling 2/3-line scroll overlap detection (`A\nB → B\nC` appends only `C` and never double-counts `B`)
  - Static logo/watermark lock (>8 s) + 1-off OCR noise quarantine + Russian aspect/prefix family linking (`[↳ base]`)

## Setup

### Windows
```powershell
pip install -r requirements.txt
python main.py        # or double-click launch.pyw
```

### Linux / Raspberry Pi 5 (wlroots Wayland)
```bash
sudo apt install grim wlr-randr python3-pyqt5 python3-venv
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt MNN
bash run.sh
```

PP-OCRv5 mobile detection + East-Slavic (`eslav`) recognition weights download automatically into `models/ocr/` on first launch.

## Data & Persistence

- **Personal Dictionary:** `%LOCALAPPDATA%\russian-subtitles\dictionary.sqlite` on Windows, `~/.local/share/russian-subtitles/dictionary.sqlite` on Linux (backward-compatible with existing `words` / `families` / `forms` tables).
- **Settings:** `settings.json` in the same folder stores manual targeting coordinates and your Interlinear Definitions toggle.
- **Session Log:** `session.log` (reset each launch).

## Credits

- OCR models: PaddleOCR PP-OCRv5 (Apache 2.0) via RapidOCR.
- Morphology: `pymorphy3` with OpenCorpora dictionaries.
- Offline Russian→English glosses: distilled from OpenRussian (CC-BY-SA).
- Offline Chinese→English glosses: CC-CEDICT (CC-BY-SA 4.0).
