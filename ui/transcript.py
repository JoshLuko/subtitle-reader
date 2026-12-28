"""Fast custom flow-painted transcript with toggleable Interlinear Definitions.

Why a custom painted scroll area instead of QTextEdit HTML:
  - Qt's RichText engine does not support inline-block / ruby layout, so true
    word-aligned interlinear definitions (gloss directly under its word, wrapping
    cleanly at window width) are impossible in QTextEdit.
  - Only entries currently visible in the viewport are painted -> O(visible),
    zero lag even with 600 subtitle entries.
  - Clicking any Russian word toggles Known/Unknown immediately, synced with
    the Personal Dictionary; Known words stay visually clean while Unknown
    words display their short gloss directly underneath.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import sys

from PyQt5.QtCore import QPoint, QRect, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter
from PyQt5.QtWidgets import QAbstractScrollArea, QApplication, QToolTip

from core.dictionary import WordToken


MAX_ENTRIES = 2000
TRIM_SLACK = 200        # trim back to MAX_ENTRIES only once this many extra entries pile up
_FONT_FAMILY = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
PAD_X = 14
PAD_Y = 12
ENTRY_GAP = 16
WORD_GAP = 10
ROW_GAP_PLAIN = 6
ROW_GAP_INTERLINEAR = 10
GLOSS_GAP = 2


@dataclass
class _PlacedWord:
    rect: QRect
    token: WordToken


@dataclass
class _EntryLayout:
    top: int
    height: int
    placed: list[_PlacedWord] = field(default_factory=list)


@dataclass
class _TranscriptEntry:
    text: str
    token_rows: list[list[WordToken]]


class InterlinearTranscript(QAbstractScrollArea):
    """Word-aligned interlinear Russian transcript with click-to-toggle Known."""

    word_clicked = pyqtSignal(str)  # lemma
    line_copied = pyqtSignal(str)   # copied single subtitle entry

    def __init__(self, parent=None, lang: str = "ru"):
        super().__init__(parent)
        self._lang = lang
        self.setFrameShape(QAbstractScrollArea.NoFrame)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.viewport().setStyleSheet("background:#101318;")
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._word_font = QFont(_FONT_FAMILY, 18)
        self._gloss_font = QFont(_FONT_FAMILY, 10)
        if hasattr(self._word_font, "setFamilies"):
            fams = ["Segoe UI", "DejaVu Sans", "Microsoft YaHei", "Droid Sans Fallback", "Noto Sans CJK SC"]
            self._word_font.setFamilies(fams)
            self._gloss_font.setFamilies(fams)
        self._word_fm = QFontMetrics(self._word_font)
        self._gloss_fm = QFontMetrics(self._gloss_font)

        self._interlinear = False
        self._entries: list[_TranscriptEntry] = []
        self._layouts: list[_EntryLayout] = []
        self._total_h = 0
        self._hovered_lemma = ""

    # -- public API ----------------------------------------------------------
    def set_language(self, lang: str) -> None:
        self._lang = lang
        self._hovered_lemma = ""
        self.clear()
    def set_interlinear(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._interlinear:
            return
        at_bottom = self._is_at_bottom()
        self._interlinear = enabled
        self._relayout()
        if at_bottom:
            self._scroll_to_bottom()
        self.viewport().update()

    def apply_event(self, action: str, text: str, token_rows: list[list[WordToken]]) -> None:
        at_bottom = self._is_at_bottom()
        if action == "replace" and self._entries:
            self._entries[-1] = _TranscriptEntry(text, token_rows)
            self._relayout_from(len(self._entries) - 1)
        else:
            # "new" or "scroll" (only novel lines are passed in for "scroll")
            self._entries.append(_TranscriptEntry(text, token_rows))
            if len(self._entries) > MAX_ENTRIES + TRIM_SLACK:
                # Batched trim: one full relayout per TRIM_SLACK new entries, not per entry
                self._entries = self._entries[-MAX_ENTRIES:]
                self._relayout()
            else:
                self._relayout_from(len(self._entries) - 1)

        if at_bottom:
            self._scroll_to_bottom()
        self.viewport().update()

    def update_known(self, lemma: str, known: bool) -> None:
        """Update Known status across all visible/stored entries and relayout cleanly."""
        changed = False
        for entry in self._entries:
            for row in entry.token_rows:
                for i, tok in enumerate(row):
                    if tok.lemma == lemma and tok.known != known:
                        row[i] = WordToken(
                            surface=tok.surface,
                            lemma=tok.lemma,
                            short_gloss=tok.short_gloss,
                            full_gloss=tok.full_gloss,
                            accented=tok.accented,
                            known=known,
                            is_russian=tok.is_russian,
                            prefix_base=tok.prefix_base,
                        )
                        changed = True
        if changed:
            at_bottom = self._is_at_bottom()
            self._relayout()
            if at_bottom:
                self._scroll_to_bottom()
            self.viewport().update()

    def plain_text(self) -> str:
        return "\n\n".join(e.text for e in self._entries)

    def session_coverage(self) -> float:
        """Return percentage of word sightings in the current transcript that are known."""
        total = 0
        known = 0
        for entry in self._entries:
            for row in entry.token_rows:
                for tok in row:
                    if tok.is_russian:
                        total += 1
                        if tok.known:
                            known += 1
        return (known / total * 100.0) if total > 0 else 0.0

    def copy_all(self) -> None:
        QApplication.clipboard().setText(self.plain_text())

    def clear(self) -> None:
        self._entries.clear()
        self._layouts.clear()
        self._total_h = 0
        self._sync_scrollbar()
        self.viewport().update()

    # -- layout --------------------------------------------------------------
    def _is_at_bottom(self) -> bool:
        bar = self.verticalScrollBar()
        return bar.value() >= bar.maximum() - 12

    def _scroll_to_bottom(self) -> None:
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _sync_scrollbar(self) -> None:
        bar = self.verticalScrollBar()
        vh = max(1, self.viewport().height())
        bar.setPageStep(vh)
        bar.setSingleStep(36)
        bar.setRange(0, max(0, self._total_h - vh))

    def _compute_entry_layout(self, entry: _TranscriptEntry, top: int, max_w: int) -> _EntryLayout:
        w_h = self._word_fm.height()
        g_h = self._gloss_fm.height()
        inter = self._interlinear

        y = top
        placed: list[_PlacedWord] = []
        usable_right = max(PAD_X + 80, max_w - PAD_X)

        for r_idx, row in enumerate(entry.token_rows):
            if r_idx > 0:
                y += ROW_GAP_INTERLINEAR if inter else ROW_GAP_PLAIN
            x = PAD_X
            line_extra_h = 0
            line_start_idx = len(placed)
            is_zh = self._lang == "zh"

            for t_idx, tok in enumerate(row):
                show_pinyin = inter and is_zh and tok.is_russian and (not tok.known) and bool(tok.accented)
                show_gloss = inter and tok.is_russian and (not tok.known) and bool(tok.short_gloss)
                word_w = self._word_fm.horizontalAdvance(tok.surface)
                py_w = self._gloss_fm.horizontalAdvance(tok.accented) if show_pinyin else 0
                gloss_w = self._gloss_fm.horizontalAdvance(tok.short_gloss) if show_gloss else 0
                cell_w = max(word_w, py_w, gloss_w)

                extra_h = 0
                if show_pinyin:
                    extra_h += GLOSS_GAP + g_h
                if show_gloss:
                    extra_h += GLOSS_GAP + g_h

                if x > PAD_X and (x + cell_w) > usable_right:
                    # Wrap to next visual line
                    line_h = w_h + line_extra_h
                    y += line_h + (ROW_GAP_INTERLINEAR if inter else ROW_GAP_PLAIN)
                    x = PAD_X
                    line_extra_h = 0
                    line_start_idx = len(placed)

                if extra_h > line_extra_h:
                    line_extra_h = extra_h
                cell_h = w_h + extra_h
                placed.append(_PlacedWord(QRect(x, y, cell_w, cell_h), tok))
                if (
                    is_zh
                    and not inter
                    and tok.surface
                    and "\u4e00" <= tok.surface[-1] <= "\u9fff"
                    and (t_idx + 1 < len(row))
                    and row[t_idx + 1].surface
                    and "\u4e00" <= row[t_idx + 1].surface[0] <= "\u9fff"
                ):
                    gap = 2
                else:
                    gap = WORD_GAP
                x += cell_w + gap

            # Advance y by the visual line's actual height
            if len(placed) > line_start_idx:
                y += w_h + line_extra_h
            else:
                y += w_h

        return _EntryLayout(top=top, height=max(w_h, y - top), placed=placed)

    def _relayout(self) -> None:
        self._layouts.clear()
        self._relayout_from(0)

    def _relayout_from(self, start_idx: int) -> None:
        max_w = max(200, self.viewport().width())
        self._layouts = self._layouts[:start_idx]
        if start_idx == 0:
            y = PAD_Y
        else:
            prev = self._layouts[-1]
            y = prev.top + prev.height + ENTRY_GAP

        for entry in self._entries[start_idx:]:
            lay = self._compute_entry_layout(entry, y, max_w)
            self._layouts.append(lay)
            y = lay.top + lay.height + ENTRY_GAP

        self._total_h = (y - ENTRY_GAP + PAD_Y) if self._layouts else 0
        self._sync_scrollbar()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        at_bottom = self._is_at_bottom()
        self._relayout()
        if at_bottom:
            self._scroll_to_bottom()

    # -- painting (viewport-culled) ------------------------------------------
    def paintEvent(self, _event) -> None:
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.TextAntialiasing, True)
        p.fillRect(self.viewport().rect(), QColor("#101318"))

        if not self._layouts:
            f = QFont(_FONT_FAMILY, 13)
            if hasattr(f, "setFamilies"):
                f.setFamilies(["Segoe UI", "DejaVu Sans", "Microsoft YaHei", "Droid Sans Fallback"])
            p.setFont(f)
            p.setPen(QColor("#5b6676"))
            waiting_msg = (
                "Waiting for Mandarin Chinese subtitles…\n"
                if self._lang == "zh"
                else "Waiting for Russian subtitles…\n"
            )
            p.drawText(
                self.viewport().rect().adjusted(24, 24, -24, -24),
                Qt.AlignTop | Qt.AlignLeft,
                waiting_msg + "Click Show area to verify or adjust the targeting zone.",
            )
            return

        scroll_y = self.verticalScrollBar().value()
        view_bot = scroll_y + self.viewport().height()
        w_ascent = self._word_fm.ascent()
        w_h = self._word_fm.height()
        g_ascent = self._gloss_fm.ascent()
        g_h = self._gloss_fm.height()
        inter = self._interlinear
        is_zh = self._lang == "zh"

        for lay in self._layouts:
            if lay.top + lay.height < scroll_y:
                continue
            if lay.top > view_bot:
                break

            for pw in lay.placed:
                tok = pw.token
                rx = pw.rect.x()
                ry = pw.rect.y() - scroll_y

                # Subtle highlight under hovered target-language word
                if tok.is_russian and tok.lemma and tok.lemma == self._hovered_lemma:
                    p.fillRect(
                        QRect(rx - 3, ry - 1, pw.rect.width() + 6, pw.rect.height() + 2),
                        QColor(80, 145, 210, 34),
                    )

                # Main word
                p.setFont(self._word_font)
                if not tok.is_russian:
                    p.setPen(QColor("#b8c4d4"))
                elif tok.known:
                    p.setPen(QColor("#dce4ee"))
                else:
                    p.setPen(QColor("#f5d98e") if inter else QColor("#eef3fa"))
                p.drawText(rx, ry + w_ascent, tok.surface)

                # Interlinear Pinyin + English gloss directly below Unknown words
                if inter and tok.is_russian and (not tok.known):
                    sub_y = ry + w_h + GLOSS_GAP
                    if is_zh and tok.accented:
                        p.setFont(self._gloss_font)
                        p.setPen(QColor("#9fd3c7"))
                        p.drawText(rx, sub_y + g_ascent, tok.accented)
                        sub_y += g_h + GLOSS_GAP
                    if tok.short_gloss:
                        p.setFont(self._gloss_font)
                        p.setPen(QColor("#7db4e0"))
                        p.drawText(rx, sub_y + g_ascent, tok.short_gloss)

    # -- mouse interaction (click to toggle Known, hover for full gloss) -----
    def _hit_test(self, pos: QPoint) -> WordToken | None:
        doc_y = pos.y() + self.verticalScrollBar().value()
        doc_x = pos.x()
        for lay in self._layouts:
            if lay.top <= doc_y <= lay.top + lay.height:
                for pw in lay.placed:
                    if pw.rect.contains(doc_x, doc_y):
                        return pw.token
                break
        return None

    def mouseMoveEvent(self, event) -> None:
        tok = self._hit_test(event.pos())
        if tok is not None and tok.is_russian and tok.lemma:
            if tok.lemma != self._hovered_lemma:
                self._hovered_lemma = tok.lemma
                self.viewport().setCursor(Qt.PointingHandCursor)
                self.viewport().update()
            status = "Known (click to mark Unknown)" if tok.known else "Unknown (click to mark Known)"
            if self._lang == "zh" and tok.accented:
                head = f"<b>{tok.lemma}</b> · {tok.accented}"
            else:
                head = f"<b>{tok.accented or tok.lemma}</b>"
            if self._lang == "zh":
                from core.zh.glossary import shared_zh_glossary
                forms = {tok.surface, *shared_zh_glossary().alt_forms(tok.surface)}
                alts = sorted(forms - {tok.lemma})
                if alts:
                    head += f" <span style='color:#8d99aa;'>({' / '.join(alts)})</span>"
            parts = [head]
            if tok.full_gloss:
                parts.append(tok.full_gloss)
            if tok.prefix_base:
                parts.append(f"<i>base: {tok.prefix_base}</i>")
            parts.append(f"<span style='color:#8d99aa;'>{status}</span>")
            # Tooltips use the desktop font (e.g. Nunito Sans on Pi, no CJK glyphs) -> name CJK fallbacks
            tip = (
                "<span style=\"font-family:'Segoe UI','Nunito Sans','DejaVu Sans',"
                "'Microsoft YaHei','Droid Sans Fallback';\">"
                + "<br>".join(parts)
                + "</span>"
            )
            QToolTip.showText(event.globalPos(), tip, self)
        else:
            if self._hovered_lemma:
                self._hovered_lemma = ""
                self.viewport().setCursor(Qt.ArrowCursor)
                self.viewport().update()
            QToolTip.hideText()

    def leaveEvent(self, event) -> None:
        if self._hovered_lemma:
            self._hovered_lemma = ""
            self.viewport().setCursor(Qt.ArrowCursor)
            self.viewport().update()
        super().leaveEvent(event)

    def _hit_entry(self, pos: QPoint) -> _TranscriptEntry | None:
        doc_y = pos.y() + self.verticalScrollBar().value()
        for entry, lay in zip(self._entries, self._layouts):
            if lay.top <= doc_y <= lay.top + lay.height:
                return entry
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            tok = self._hit_test(event.pos())
            if tok is not None and tok.is_russian and tok.lemma:
                self.word_clicked.emit(tok.lemma)
                return
        elif event.button() == Qt.RightButton:
            entry = self._hit_entry(event.pos())
            if entry is not None and entry.text:
                QApplication.clipboard().setText(entry.text)
                self.line_copied.emit(entry.text)
                return
        super().mousePressEvent(event)
