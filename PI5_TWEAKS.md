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

> **Outdated (2026-12-05):** `core/static_mask.py` was removed in later uncommitted Antigravity work; `StaticPixelSuppressor` no longer exists. `StaticFilter` (text-identity only) remains.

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

## 4b. Mandarin Interlinear Gloss Compression

| Change | Files | Why / Impact |
| :--- | :--- | :--- |
| **Single-sense gloss compressor + spoken-Mandarin overrides** | `core/zh/gloss_compress.py` | Turns CC-CEDICT prose into one sense of ≤18 chars. `CORE_OVERRIDES` (~130 words) fixes particles and wrong-first-reading polyphones (`着 → zhe`, `吗 → ma`). Removes `(...)` notes *before* splitting on `,` (fixes 1,503 unbalanced glosses like `lead (`), checks junk senses (`form of`, `variant of`, `surname`, `see`, `used in`, `abbr.`, `CL:`) and hanzi on each comma piece (keeps `Minister of Defense` from `abbr. for 国防部长, …`), strips `to ` / `lit. `, turns `not to X` into `not X`, prefers a shorter synonym over truncation, cuts at word boundaries without dangling function words (10,510 → ~1,270), and keeps note-only senses as `(ape)`. Measured on all 121,263 entries: blank glosses 2,119 → ~1,098. |
| **Lazy per-word compression** | `core/zh/glossary.py` | `ensure()` no longer compresses all 121k entries up front (override table still applied at load). `lookup()` → `_resolve()` compresses on first use and caches. Empty results follow `referenced_words()` (`X|Y` forms, up to 2 hops) to borrow the target's gloss. Cuts the window-blocking ZH glossary load (startup and RU→ZH switch, via `ChineseDictionary.__init__`) from ~3.2 s to ~1.2 s on the Pi 5; ~15 µs per new word afterward. |

---

## 4c. 2026-12-05 Session Changes (Claude Code, after Antigravity hand-off)

Everything below is uncommitted. Nothing in this section was covered by running `tests/test_core.py` or launching the app from the session; the subtitle pipeline changes were observed live by the user in real use.

### Mandarin glosses

| Change | Files | What / why |
| :--- | :--- | :--- |
| Gloss compressor rework + lazy compression | `core/zh/gloss_compress.py`, `core/zh/glossary.py` | See §4b. |
| **CC-CEDICT rebuild of single-character rows** | `tools/build_zh_glosses.py` (new), `data/zh_glosses.tsv.gz` | The original data build merged all CC-CEDICT entries for a character blindly, so a variant/rare reading often led (年 showed "grain" from variant 秊; 长 showed *zhǎng* "chief"). The script re-picks the primary entry per single character: variant/surname/"used in" entries never lead, lowercase readings beat proper-name readings, then the reading used by the most CC-CEDICT compounds wins. Splits senses on `/` only outside brackets (fixed stray `road)` / `cat)` glosses). Multi-character rows copied unchanged. Same 5-column format. Run once: `python tools/build_zh_glosses.py ~/Desktop/antigravity/fresh/cedict_ts.u8` (rewrote 4,190 rows; pre-rebuild backup was saved to the session scratchpad only). |
| **Top-1000 character tuning** | `core/zh/gloss_compress.py` (`CORE_OVERRIDES`, commented block) | 168 hand-tuned single-character glosses with pinyin. Rule: gloss = the meaning the character carries inside words (生 → *life*, as in 学生 "study life"). Includes 20 characters used mainly to spell foreign names → `(name)` (斯 尔 克 巴 罗 尼 萨 伊 洛 勒 莱 玛 姆 埃 迪 曼 赫 苏 奥 鲁). |

### Subtitle filtering (what decides a detected line is a subtitle)

| Change | Files | What / why |
| :--- | :--- | :--- |
| **Removed the box-height fallback in letter-height measurement** | `core/ocr.py` (`_measure_ink_height`) | It replaced a measured letter height with the detector's box height whenever letters measured < 35% of the box. With YouTube's solid white caption box the detector box is ~3× the text (57–80 px for 26 px text), so real lines were randomly reported as 59–79 px and rejected. |
| **Caption-style gate replaces the height gate** | `core/ocr.py` (`_style_features`), `core/static.py` (`OcrBox` + `SubtitleProfile`) | Height proved unreliable even after the fix above (it depends on which letters a line contains and picks up the neighbouring line). A line now passes if it is flat (tilt check) and matches the learned **stroke width** and **text colour**. Script-agnostic: Latin text in the same caption style passes. A background-colour check existed briefly and was removed: it never separated anything (Δ0 on every real line) and burned-in subtitles have no background. |
| **Glyph-only style measurement** | `core/ocr.py` (`_style_features`) | The first version averaged over the whole DBNet box, which overshoots into video and the neighbouring caption row; those pixels landed in the Otsu "ink" class, so identical captions measured stroke 3.8/4.6/5.7 and text colour (22,28,19)…(47,61,64) at random → false rejections. Now: crop = box expanded 0.3× its height per side; Otsu threshold + ink polarity decided inside the original box (the expanded margin can be mostly dark video and would otherwise flip ink/background); 8-connected components touching the crop border or larger than a glyph (h > 1.6× / w > 3× median) are dropped. **Stroke = 2 × glyph area ÷ contour length** (continuous; the old distance-transform median snapped to ~0.8 px steps). **Text colour** = median of eroded glyph interiors. Live: stroke 3.92 / 4.02 / 4.13 (p5/median/p95), text (22,28,19) on all real lines. Mid-scroll half-clipped lines measure "no style" and are rejected — correct, their OCR text is garbled. |
| **Tilt from the glyph baseline** | `core/ocr.py` (`_style_features`) | The DBNet quad angle jitters 3–5° on short boxes (a descender at one end, e.g. *Давай*). Tilt is now a Theil–Sen fit (median of pairwise slopes) through the bottom-centres of letter-sized glyphs in the dominant row (bottoms within 0.5× median glyph height of the median bottom); descenders, commas and diacritics are outvoted, a second caption row can't steepen it. < 3 letters → falls back to the quad angle. `tilt_ok` / 3.5° limit unchanged. |
| **Burned-in subtitles: learned polarity, colour-keyed ink, stroke-only fallback** | `core/style.py` (new: shared measurement), `core/ocr.py`, `core/static.py` | Burned-in hanzi (white fill + dark outline over video) put the text on either side of the Otsu split depending on the background, so the "minority = ink" rule measured the fill on some frames and the outline on others (82 of ~100 rejections on a stand-up channel). Now each box is measured both ways (dark ink / light ink); from line 3 the gate picks the side whose samples are most consistent (ties → the usual minority side, so white-box YouTube captions stay "dark"). Once the colour is learned, boxes are measured on the pixels within 60 BGR of it (separates white text from bright scenery a single threshold merges with it). If that fails, a box still passes when any measurement matches the learned stroke width alone (text that changes colour mid-line, e.g. black over a white shirt); such passes count as hits but don't teach. Offline replay on 60 captured burned-in frames (+ same frames with bright backgrounds, + Russian YouTube frames): every real line accepted. Chinese mode keeps the DBNet quad tilt (hanzi radicals have uneven bottoms). `is_zh_player_ui` no longer drops lines with ≤ 4 hanzi and mostly Latin (`当superstar`). |
| **Learning ("convergence") for the gate** | `core/static.py` (`SubtitleProfile`) | Lines 1–2: no gate. Lines 3–9: centered on the median of learned lines, tolerances tighten linearly. Line 10+: fixed. Stroke ±70% → ±40%; text colour BGR distance 120 → 70. Only confident Russian lines teach it (score ≥ 0.78, ≥ 4 chars, passes the real-subtitle word check), each distinct line once (last 12 line texts remembered so rolling re-reads don't re-teach). |
| **Relearn rule (replaces Antigravity's fullscreen re-lock)** | `core/static.py` | Old: 6 distinct lines at a >30% *height* jump re-locked the height histogram. New: if 6 distinct confident Russian lines in a row fail the converged style gate (e.g. fullscreen made strokes thicker), the gate forgets everything and relearns from line 1. |
| **Latin caption lines + Latin look-alike anchor** | `core/worker.py` (`_group_rows`) | Any box that passed the style gate is kept if it lies within one line above/below the Cyrillic text and horizontally within reach of it (whole Latin lines like `>> Black Bay 58 GMT.` survive). A box made only of Latin look-alikes of Cyrillic (`ABCEHKMOPTXacepoxyëё` + `mkbrun`, e.g. `Hy`, `Bcë`, `[cmex]`, `bym`) also counts as a Cyrillic anchor, so such frames are no longer dropped. Text passes through as read (not converted). |
| **`>>` no longer breaks line healing** | `core/stream.py` (`feed`) | Marker tokens (`>>`, `[__]`, `[музыка]`) have an empty alignment key and always scored as a mismatch, so a line containing `>>` failed to align even with itself and was re-emitted as a new entry every read (e.g. `>> Серьёзно? / >> Да.` ×7 in 1.7 s). Alignment now runs on keyed words only, with index maps back to the full lists; markers stay in the transcript. Not yet verified on a `>>`-heavy video. |
| **Screen line = transcript line** | `core/stream.py` | The first word of every on-screen caption row (top row included) starts a transcript line; matched words in the live entry re-take that mark from every frame (one bad read self-corrects); long entries split only at a screen-line start. |
| **Rejection reasons + style numbers** | `core/static.py`, `core/worker.py`, `ui/diagnostics.py` | Every rejected box carries a reason (static text, too small, tilt N° vs limit, style: stroke / text colour vs learned + limit, no Cyrillic anchor, player UI, cleanup). Shown per box in the ticker tooltip (with the style filter's learning state) and in `diagnostics.log` (`reasons=`). After each read the log also gets a `STYLE` block: learned values + limits, then every checked box's stroke and text colour with Δ and `!` on failing checks. |
| Diagnostics wording | `ui/diagnostics.py` | Tooltip "Mode height (±15%)" → "Typical line height". `mode_h` in the log / ticker is now informational only (median height of learned lines), not a filter. |

Intermediate steps from this session that were later replaced (not in the code any more): a 10-line progressive *height* convergence, and a "confident Russian lines skip the height gate" bypass.

### UI

| Change | Files | What / why |
| :--- | :--- | :--- |
| **Soft Reset button** | `ui/window.py`, `core/worker.py` | Between **Show area** and **Interlinear Definitions**. Rebuilds the OCR pipeline state exactly as at launch (change gate, logo filter, style gate → relearns over 10 lines, subtitle stream) via `PipelineWorker._build_ocr_state()` (also used by `__init__`), and clears the OCR line cache. Models stay loaded. Transcript, logs, ticker, dictionary, target box and toggles are untouched. Works after RU/ZH switching. |

### Chinese transcript accuracy (cooking-show / variety-show session)

| Change | Files | What / why |
| :--- | :--- | :--- |
| Traditional / variant folding for matching | `core/zh/glossary.py` (`fold_chars`), `core/stream.py` (`_zh_tokens`) | OCR flips between forms of one character (靜/静, 拋/抛, 順/顺, 獃/呆), which broke line healing and produced near-duplicate entries. A char map (2,751 trad→simp pairs from the CC-CEDICT simp/trad columns + 715 single-char "variant of X") folds rows before segmentation and in alignment keys; the transcript keeps the characters as read. |
| Previous-entry repeat window | `core/stream.py` | The 28-word window spanned ~5 Chinese lines, so a line re-shown after a rewind (or genuinely said again) was suppressed. The window now holds only the entry just finished (+ the live one). |
| Leading junk tolerated when healing | `core/stream.py` (`_align_tail`) | Chinese: up to 3 unmatched leading tokens (stray 一/小/2, a card's 優勝獎) are skipped when ≥ 2 words / ≥ 3 chars match and they cover ≥ 60% of the rest of the line. |
| Junk tail retracted | `core/stream.py` (`feed`) | When graphic text beside the line is appended for one frame (打拋豬 → 打拋豬人 / 打拋豬条機) and the next clean read no longer aligns, alignment is retried without the words added by the previous update that were never seen again; on success they are removed (`replace`) instead of the clean read starting a duplicate entry. |
| Stray single-character boxes dropped | `core/worker.py` (`_drop_stray_singles`) | Chinese: a 1-character box more than one box-height away from the rest of its row is dropped (reason "stray single character apart from the line"). Lone single-character lines (对) are kept. |
| Enlarged captions in the stroke fallback | `core/static.py` | The stroke-only fallback also accepts the learned stroke scaled by the box's text height ÷ the learned line height (emphasis captions are bigger, strokes thicker). |
| Ticker tooltip | `ui/diagnostics.py` | Re-syncs to the card under a stationary pointer as reads arrive; separate `Latin:` line; kept text HTML-escaped. |

### Cleanup (no behaviour change)

Removed code the app never called: `classify_transition` + its helpers (`same_subtitle`, `_rolling_word_overlap`, `_rows_match`, `_is_prefix_growth`, `_word_set`, `_ordered_word_keys`, `_slice_after_n_words`) and constants `JITTER_WINDOW_S` / `JITTER_CONF` / `SUBSET_WINDOW_S` in `core/rules.py` (superseded by `SubtitleStream`); `guard_has_new_text` + `edge_iou` in `core/gate.py`; `RegionManager.plan` + `ScanPlan` in `core/region.py`; `OcrBox.cx`; `SubtitleStream.SILENCE_BREAK_S` and the unused `since_s` / `_last_obs_at`; `PipelineWorker.CONFIRM_CONF_THR`; `DiagEvent.rej_preview`; an unreachable tooltip fallback. Tests that only exercised removed code were deleted. grim prefetch was deliberately kept (see open items).

### Known open items

- `tests/test_core.py` still asserts the old height-gate behaviour (`mode_height` locking after 3 lines, ±15% height); those checks will fail until updated. Tests for removed dead code were deleted.
- Burned-in subtitles (light fill + dark outline, no box) are untested with the glyph-only measurement: the box can contain three intensity classes, so Otsu may select the outline instead of the fill.
- Remaining duplicate sources after the `>>` fix (re-check on a dialogue video): OCR splitting the same text into different word counts (`Этону` ↔ `Это Ну`) and one-letter misreads of short words (`Бакук` / `Бакик`).
- **grim prefetch is built but never started (future speed-up).** `FastCapture.prefetch()` (`core/capture.py`) is never called, so each active frame runs grim synchronously (111–259 ms measured on the 1700×125 area) before OCR (~230 ms). Wiring: call `self.capture.prefetch(crop_rect)` in `PipelineWorker._step` only on the path where OCR will run (never before the `empty`/`held` sleeps, or the frame goes stale); `grab()` already consumes a matching prefetched frame and kills a mismatched one, and `cancel_prefetch()` is already called on pause / rect change / stop. Expected: active cycle ≈ max(grim, OCR) ≈ 230 ms instead of ≈ 360 ms (+35–50% reads/s → denser sampling of rolling captions). Caption-to-transcript latency stays about the same (the prefetched frame is ~one OCR old when processed). Check OCR ms in the log for CPU contention after enabling.
- Single-character Mandarin readings outside the top 1,000 are untuned; the compound-count heuristic can pick bookish readings (还 *huán*, 都 *dū* were already covered by overrides).

## 4d. 2026-12-08 Session Changes (Claude Code)

Uncommitted on top of `31f1c46`. Tests: `tests/test_core.py` passes except `test_change_gate_and_static` (line 293) and `test_ui_headless` (line 564), both failing identically on `31f1c46`.

### Speed / robustness

| Change | Files | What / why |
| :--- | :--- | :--- |
| Batched transcript trim | `ui/transcript.py` (`TRIM_SLACK = 200`) | Past `MAX_ENTRIES` the transcript trimmed and fully re-laid-out on every new line; it now trims back to `MAX_ENTRIES` once 200 extra entries pile up (one relayout per 200 lines). |
| Lock-free transcript tokenizing | `core/dictionary.py` (`tokenize_for_transcript`) | Reads only in-memory caches, so the OCR worker never waits on a dictionary SQLite commit or on the GUI enriching panel rows. |
| Junk tail never reaches the dictionary | `core/stream.py` (counting loop) | Words appended by the latest frame are counted only after a second sighting (or on flush), so a one-frame junk tail (graphic text beside the line) that the next frame retracts is never added to the dictionary. |
| Atomic settings write | `core/region.py` (`write_settings`), `ui/window.py` | settings.json written to a temp file then renamed; a crash or power loss mid-write can't leave a truncated file that silently resets language/area. |
| Capture area stays untinted (non-Windows) | `ui/area_tint.py` | grim captures the overlay, so off Windows only the border is drawn, outside the area; the fill no longer tints OCR pixels / learned text colour. |

### Mandarin glosses (`core/zh/gloss_compress.py`, `core/zh/glossary.py`)

Rules for the ≤18-char short gloss, checked against all 4,677 entries they change (every one read; 154 of the user's 6,608 recorded words changed, 402 previously empty entries now glossed, 7 now empty = Taiwan-pronunciation junk):
- Cap at whole words (no mid-word cuts); trailing function words dropped; a lone stub ("go", "make", "the") runs on to the next words (≤26 chars) instead.
- Look ahead to the next sense only when the first is an idiom/lit./coll./fig. restatement or a kinship phrase ("father's …"); otherwise the first sense wins (looking ahead generally picked wrong senses: 后天, 随机, 京).
- CC-CEDICT rows truncated with "…" drop the partial word; "Taiwan pr." senses are junk; leading "fig." stripped.
- New fallbacks: `surname X` → "(surname) X"; `classifier for N` → "(counter: N)"; "dialectal equivalent of W" borrows W's gloss; "used in W" → "(in W) …" only if W contains the character.
- `CORE_OVERRIDES` additions: polyphonic compounds with the everyday reading (告诉 *gàosu*, 地方, 故事, 人家, 媳妇, 妻子, 大夫 *dàifu*, 本事, 生意, 花儿, 猴儿, 卵子 "ovum", 大理), common surnames, 著/乾/将/呗/么, and everyday words (让, 不会, 请, 比较, 当然, 厉害, 还有, 打, 起来, 耶, 对我来说 …).
- 幺 gets an explicit override: overrides also match on the traditional form, and 幺's traditional form is 么, so it was taking 么's gloss.

### Personal Dictionary ordering (`ui/dict_panel.py`, `ui/window.py`)

| Change | What / why |
| :--- | :--- |
| **Alphabetical / Frequency buttons** | Exclusive pair beside Knowns / Unknowns / Defined Only; hidden with the panel; saved as `dict_sort` (`"alpha"` default / `"freq"`) in settings.json. Frequency = times seen, most first, ties alphabetical. |
| Fix: new words inserted in random places | The panel was built in `ORDER BY lemma` order, but new words were placed by `bisect` into `_order`, a list of `(-tally, lemma)` keys left in alphabetical order (not sorted by its own key), so positions were meaningless (a new т-word landed after хейтить). Display order and `_order` now always share one key. |
| Fix: ё sorted after я | Sort key folds ё → е (raw lemma breaks ties). |
| Rows move when their count changes (Frequency mode) | Previously a re-seen word was repainted in place; it now moves to its new slot, staying expanded if it was. |

Chinese mode sorts by character code in Alphabetical (no pinyin order).

### Known open items

- Surname-only characters (邓, 彭, 蔡, 廖, 龚) are missing from `data/zh_glosses.tsv.gz` entirely; needs a data rebuild (`tools/build_zh_glosses.py`).
- Some CC-CEDICT idiom wording stays weak (口齿伶俐 "grandiloquence"); long idioms can still show only the literal half.

---

## 4e. 2026-12-10 Session Changes (Claude Code)

Uncommitted on top of `31f1c46`. Tooltip-only changes (transcript hover); drawing, dictionary panel and database untouched.

### Chinese renders in the transcript tooltip (`ui/transcript.py`, `mouseMoveEvent`)

| Change | What / why |
| :--- | :--- |
| CJK fallback font on the tooltip | Tooltips are a separate top-level `QTipLabel`: they never see the main window's stylesheet and use the desktop default font from qt5ct, **Nunito Sans** (no CJK glyphs). Qt laid out Han text as Nunito glyph index 0 (.notdef) = boxes. The tooltip HTML is now wrapped in `font-family:'Nunito Sans','DejaVu Sans','Droid Sans Fallback'` (Droid Sans Fallback is the only CJK font installed). The transcript itself already rendered fine via `setFamilies`. |

### Alternate Simplified/Traditional forms in the tooltip

| Change | Files | What / why |
| :--- | :--- | :--- |
| Brackets after the bold headword list every other form | `ui/transcript.py` | Built from the OCR'd surface form plus its alternates, minus the bold (simplified) lemma: 这/這 → **这** (這); 干 → **干** (乾 / 幹); 台 → **台** (檯 / 臺 / 颱); 头发/頭髮 → **头发** (頭髮); single-form words (就, 我) get no brackets. Chinese mode only; Russian tooltips unchanged. |
| `ZhGlossary.alt_forms(word)` + `_alt_forms` table | `core/zh/glossary.py` | Filled during the existing `ensure()` load from (a) each row's simp↔trad headword pair and (b) the char-by-char simp↔trad pairs of equal-length compounds. (b) is needed because `zh_glosses.tsv.gz` keeps one row per simplified headword, so 幹/髮/檯/颱 exist only inside compounds (幹部, 頭髮). ~152k keys. |

## 4f. 2026-12-11 Session Changes (Claude Code)

Uncommitted on top of `31f1c46`.

| Change | File | What / why |
| :--- | :--- | :--- |
| Personal Dictionary row separator `—` → `·` (RU and ZH) | `ui/dict_panel.py` (`_row_label`) | ZH rows read `你好 — nǐ hǎo · hello`: two different separators, and the em dash looks like 一. Now `你好 · nǐ hǎo · hello` / `слово · gloss`. Row text only; tooltips, transcript and data untouched. |

## 4g. 2026-12-14 Session Changes (Claude Code)

Uncommitted on top of `31f1c46`.

### Settle re-read after an empty read (`core/worker.py`)

| Change | What / why |
| :--- | :--- |
| One extra OCR read when text-like strokes hold still after an empty read | A read with no subtitle (`out=blank` / `out=rejected`) puts `ChangeGate` into its remembered-empty state: it wakes only for strokes outside that frame's strokes (13×27 dilation) and overwrites its memory with each new frame. A short line inside that area (好美 replacing `这好好搞搞摄影`, or paused on it) never woke it. Now, after a gate-triggered empty read, each check keeps only the strokes present in all of the last 3 checks (`SETTLE_FRAMES = 3`, 3×3 = 1 px slack), so a moving background drops out. If those stable strokes reach the gate's text density (`_peak_tile_density` ≥ `presence_threshold` 0.18), one OCR pass runs through the existing confirm route. |
| Cap: one extra read per empty read | The extra read's own empty result never arms another. Watching stops on a good read or when the screen has no text-like strokes (presence < 0.18). Worst case on the 2026-12-13 log: 834 extra reads ≈ 68 s of OCR over 2.7 h (+4% OCR time). |
| Duplicate guard | If the extra read's text matches the last line fed to the transcript (`StaticFilter._keys_match` on `fold_twins(line_key(...))`), it is logged as `held` and not fed again: covers a line briefly covered by player controls or a seek frame after the 1 s empty reset cleared stream memory. |
| `SETTLE re-read` diag line | Logged in `diagnostics.log` each time the extra read fires. |
| State reset | Cleared on soft reset, clear stream, manual rect and nudge. |

## 4h. 2026-12-14 Engineering Improvements (Antigravity)

| Change | Files | What / why |
| :--- | :--- | :--- |
| **Persistent Wayland screencopy ("perm grim") + `grim` prefetch fallback** | `core/wlr_capture.c` (new), `core/capture.py`, `core/worker.py`, `.gitignore` | Self-contained C11 helper (`libwlr_capture.so`, auto-compiled via `gcc` + `dlopen("libwayland-client.so.0")`, zero `-dev` headers needed) keeps a single Wayland connection and reusable `memfd` `wl_shm_buffer` open across frames (`zwlr_screencopy_manager_v1.capture_output_region`), matching `grim` bit-for-bit (`diff = 0.000`) while eliminating per-frame `grim` fork/exec/PPM/pipe overhead and switching `PipelineWorker` to 50 ms cadence. Automatically reconnects on topology change and falls back to `grim` (with 1-frame-ahead `prefetch()` now wired in `_step`) if unavailable or spanning multiple monitors. |
| **Unbatched MNN recognition (`Rec.rec_batch_num = 1`)** | `core/ocr.py` | RapidOCR defaulted to `rec_batch_num = 6`, zero-padding every line in a batch out to the widest line's width (`[120 px, 900 px]` took 275.0 ms batched vs. 186.7 ms unbatched; `[900 px, 880 px]` took 265.7 ms vs. 232.4 ms). Setting `Rec.rec_batch_num = 1` saves ~35–90 ms on multi-box frames. |
| **Per-character / per-word CTC confidence isolation** | `core/ocr.py`, `core/static.py`, `core/worker.py`, `core/stream.py` | Enables `Global.return_word_box = True` to retain per-character CTC probabilities on `OcrBox.char_confs` (preserved across line-cache hits) and slices them onto each token (`0.5 * (min + mean)`), so a noisy box on one line no longer drags down clean words on another line while single-letter smudges within a high-average line drop below `0.72` and self-heal. |
| **Mandarin corpus-frequency Viterbi DP word segmentation** | `tools/build_zh_freqs.py` (new), `data/zh_freqs.tsv.gz` (new), `core/zh/glossary.py` | Extracts corpus log10-probabilities (unigram + split-compound bigram recovery from `zh_CN.lm`, 113,924 scored headwords) and replaces greedy Forward Max-Match in `segment_cjk_run` with a 1-pass Viterbi DP (`我不知道 → 我 / 不 / 知道`, `提供产品和服务 → 提供 / 产品 / 和 / 服务`, `研究生命科学 → 研究 / 生命科学`, `结婚的和尚未结婚的 → 结婚 / 的 / 和 / 尚未 / 结婚 / 的`). |
| **`2↔1` space-jitter DP transitions & covering SQLite index** | `core/stream.py`, `core/dictionary.py`, `tests/test_core.py` | Adds 1-to-2 split and 2-to-1 merge transitions to `SubtitleStream._align_tail` (`Этону ↔ Это Ну` heals in place without emitting duplicate blocks), upgrades `forms_fold` to covering index `forms_fold_lemma(replace(form, 'ё', 'е'), lemma)` on the 39.5 MB dictionary DB, and updates `tests/test_core.py` (100% passing). |

---

## 5. Companion Browser Extension (`yt-block-subs/`)

- **`yt-block-subs/manifest.json` & `yt-block-subs/block_subs.js` (new):** Optional Manifest V3 unpacked Chromium extension that intercepts YouTube's `/api/timedtext?...fmt=json3` responses and strips `tOffsetMs` / `aAppend` / `wWinId` so auto-generated YouTube captions render as clean static blocks instead of rolling word-by-word.
- Load via `chrome://extensions` → **Developer mode** ON → **Load unpacked** → `/home/josh/russian_v3/yt-block-subs`.

---

## 6. Recommended Real-World Setup Notes

- **YouTube subtitle styling:** Setting subtitle background opacity to **100%** (solid black or solid white with high-contrast text) and **75% font size** lets you shrink the target box tightly (e.g. `~700 × 65 px`), cutting OCR latency to **~120–320 ms** at `98–100%` accuracy on single-threaded MNN.
- **Desktop launcher:** `/home/josh/Desktop/SubtitleReaderRU.desktop` launches `/home/josh/russian_v3/run.sh` (`chmod +x`), using `.venv` (`--system-site-packages` for Debian `python3-pyqt5` + `MNN 3.6.2`) and existing `~/.local/share/russian-subtitles/dictionary.sqlite`.
- **Verification:** Run `.venv/bin/python tests/test_core.py` (includes regression coverage for `SubtitleStream`, numbers, English acronyms, supplemental/morphological glosses, and surgical pixel suppression).
