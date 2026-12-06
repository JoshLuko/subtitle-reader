"""Personal Dictionary side panel: Known/Unknown bifurcation, glosses, prefix links,
and expandable inflected-form counts.
"""

from __future__ import annotations

import bisect
import unicodedata

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QHeaderView,
    QLineEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.dictionary import FamilyRow, PersonalDictionary


class DictionaryPanel(QWidget):
    """Expandable lemma family tree with instant Known/Unknown toggle and search."""

    known_toggled = pyqtSignal(str, bool)  # (lemma, new_known)

    CHECK = "\u2713"
    DASH = "\u2013"

    def __init__(self, dictionary: PersonalDictionary, parent=None):
        super().__init__(parent)
        self.d = dictionary
        self.show_known = True
        self.show_unknown = True
        self.defined_only = False
        self._query = ""
        self._items: dict[str, QTreeWidgetItem] = {}
        self._order: list[str] = []

        self._bold = QFont()
        self._bold.setBold(True)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter dictionary…")
        self.search.setClearButtonEnabled(True)
        self.search.setStyleSheet(
            "QLineEdit { background:#141920; color:#e6ebf2; border:1px solid #2b3440;"
            " border-radius:6px; padding:5px 8px; font-size:13px; }"
            "QLineEdit:focus { border-color:#4b9e72; }"
        )
        self.search.textChanged.connect(self._on_search)
        lay.addWidget(self.search)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setIndentation(0)
        self.tree.setUniformRowHeights(True)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.setSelectionMode(QTreeWidget.NoSelection)
        self.tree.setFocusPolicy(Qt.NoFocus)

        hdr = self.tree.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tree.setColumnWidth(0, 28)

        self.setStyleSheet(
            'QWidget { font-family:"Segoe UI", "DejaVu Sans", "Droid Sans Fallback", sans-serif; }'
        )
        self.tree.setStyleSheet(
            "QTreeWidget { background:#141920; border:1px solid #2b3440;"
            " border-radius:6px; font-size:14px; }"
            "QTreeWidget::item { padding:3px 2px; }"
        )
        self.tree.itemClicked.connect(self._clicked)
        lay.addWidget(self.tree, 1)

        self.setMinimumWidth(290)
        self._build()

    # -- rows ----------------------------------------------------------------
    def _row_label(self, fam: FamilyRow) -> str:
        parts = [fam.lemma]
        if fam.short_gloss:
            parts.append(f"— {fam.short_gloss}")
        if fam.prefix_base:
            parts.append(f"[↳ {fam.prefix_base}]")
        return " ".join(parts)

    def _row_tooltip(self, fam: FamilyRow) -> str:
        lines = [fam.accented or fam.lemma]
        if fam.full_gloss:
            lines.append(fam.full_gloss)
        if fam.prefix_base:
            lines.append(f"Linked base: {fam.prefix_base}")
        lines.append(f"Forms: {fam.nforms} · Seen: {fam.tally}")
        return "\n".join(lines)

    @staticmethod
    def _fold_accents(s: str) -> str:
        return "".join(
            c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn"
        )

    def _matches_filter(self, it: QTreeWidgetItem) -> bool:
        known = bool(it.data(0, Qt.UserRole))
        if not (self.show_known if known else self.show_unknown):
            return False
        if self.defined_only and not bool(it.data(0, Qt.UserRole + 1)):
            return False
        if not self._query:
            return True
        lemma = (it.data(1, Qt.UserRole) or "").lower()
        text = it.text(1).lower()
        if self._query in lemma or self._query in text:
            return True
        q_bare = self._fold_accents(self._query).replace(" ", "")
        return bool(q_bare) and q_bare in self._fold_accents(text).replace(" ", "")

    def _make(self, fam: FamilyRow) -> QTreeWidgetItem:
        it = QTreeWidgetItem(["", "", ""])
        it.setData(1, Qt.UserRole, fam.lemma)
        it.setFont(0, self._bold)
        it.setTextAlignment(0, Qt.AlignCenter)
        it.setForeground(2, QColor("#6c7787"))
        it.setTextAlignment(2, Qt.AlignRight | Qt.AlignVCenter)
        self._paint(it, fam)
        return it

    def _paint(self, it: QTreeWidgetItem, fam: FamilyRow) -> None:
        it.setText(0, self.CHECK if fam.known else self.DASH)
        it.setForeground(0, QColor("#4fd08a" if fam.known else "#f2c46d"))
        it.setText(1, self._row_label(fam))
        it.setForeground(1, QColor("#c8d3e0" if fam.known else "#eef3fa"))
        it.setText(2, f"{fam.nforms} ({fam.tally})")
        it.setData(0, Qt.UserRole, bool(fam.known))
        it.setData(0, Qt.UserRole + 1, bool(fam.short_gloss))
        tip = self._row_tooltip(fam)
        it.setToolTip(0, "Click to toggle Known / Unknown")
        it.setToolTip(1, tip)
        it.setToolTip(2, tip)
        it.setHidden(not self._matches_filter(it))

    def set_dictionary(self, dictionary) -> None:
        self.d = dictionary
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self._query = ""
        self._build()

    def _build(self) -> None:
        self.tree.setUpdatesEnabled(False)
        try:
            self.tree.clear()
            self._items.clear()
            self._order.clear()
            fams = self.d.families()
            items = []
            for fam in fams:
                it = self._make(fam)
                self._items[fam.lemma] = it
                items.append(it)
            self._order = [(-f.tally, f.lemma) for f in fams]
            self.tree.addTopLevelItems(items)
            for it in items:
                it.setHidden(not self._matches_filter(it))
        finally:
            self.tree.setUpdatesEnabled(True)

    def _fill_children(self, it: QTreeWidgetItem) -> None:
        lemma = it.data(1, Qt.UserRole)
        kids = []
        for form, count in self.d.forms(lemma):
            c = QTreeWidgetItem(["", "    " + form, f"{count}"])
            dim = "#9aa4b2" if count else "#556070"
            c.setForeground(1, QColor(dim))
            c.setForeground(2, QColor(dim))
            c.setTextAlignment(2, Qt.AlignRight | Qt.AlignVCenter)
            kids.append(c)
        it.addChildren(kids)

    # -- public updates ------------------------------------------------------
    def counts(self) -> tuple[int, int]:
        if self.defined_only:
            items = [it for it in self._items.values() if it.data(0, Qt.UserRole + 1)]
        else:
            items = list(self._items.values())
        known = sum(1 for it in items if it.data(0, Qt.UserRole))
        return known, len(items) - known

    def undefined_count(self) -> int:
        return sum(1 for it in self._items.values() if not it.data(0, Qt.UserRole + 1))

    def refresh_lemmas(self, lemmas: list[str]) -> None:
        for lem in dict.fromkeys(lemmas):
            fam = self.d.family(lem)
            if fam is None:
                continue
            it = self._items.get(lem)
            sort_key = (-fam.tally, lem)
            if it is None:
                it = self._make(fam)
                idx = bisect.bisect_left(self._order, sort_key)
                self._order.insert(idx, sort_key)
                self._items[lem] = it
                self.tree.insertTopLevelItem(idx, it)
                self._paint(it, fam)
            else:
                self._paint(it, fam)
                if it.isExpanded():
                    it.takeChildren()
                    self._fill_children(it)

    def set_filter(self, known: bool, unknown: bool, defined_only: bool | None = None) -> None:
        self.show_known = known
        self.show_unknown = unknown
        if defined_only is not None:
            self.defined_only = defined_only
        self._reapply_filters()

    def _on_search(self, text: str) -> None:
        self._query = text.strip().lower()
        self._reapply_filters()

    def _reapply_filters(self) -> None:
        for it in self._items.values():
            it.setHidden(not self._matches_filter(it))

    def _clicked(self, item: QTreeWidgetItem, col: int) -> None:
        lemma = item.data(1, Qt.UserRole)
        if not lemma:
            return
        if col == 0:
            new_known = self.d.toggle(lemma)
            fam = self.d.family(lemma)
            if fam is not None:
                self._paint(item, fam)
            self.known_toggled.emit(lemma, new_known)
        elif item.isExpanded():
            item.setExpanded(False)
            item.takeChildren()
        else:
            self._fill_children(item)
            item.setExpanded(True)
