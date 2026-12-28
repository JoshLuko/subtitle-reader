# Notes

## 2026-12-27: Dropped-word healing in `core/stream.py`

**Symptom:** A word missed on an earlier OCR frame (e.g., `Ладно,` in `как бы. ребят, это` → `как бы. Ладно, ребят, это всё,`) was permanently omitted from the emitted transcription even after subsequent frames read it cleanly.

**Cause:** `_align_tail` skipped the inserted word between matched anchors, and `SubtitleStream.feed` only healed `old_span` with `new_span` for `low_conf_heal` (`min_old_conf < 0.72`) or `space_split_heal`.

**Fix:** Added `dropped_word_heal` in `core/stream.py` (`len(new_span) > len(old_span)`, `min_new_conf >= 0.80`, `new_known >= old_known`) so missed words between matched anchors are spliced into `self._para`.
