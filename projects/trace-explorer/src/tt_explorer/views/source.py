"""Source view for the trace workspace."""

from PySide6.QtCore import QSignalBlocker
from PySide6.QtGui import QColor, QTextCursor, QTextFormat
from PySide6.QtWidgets import (
    QPlainTextEdit,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.ui.controls import box, button, combo, label
from tt_explorer.ui.help import help_button
from tt_explorer.ui.style import SELECTED, font


class SourceView(QWidget):
    def __init__(self, selection, config):
        super().__init__()
        self.selection = selection
        self.config = config
        layout = QVBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        self.docs = []
        bar, row = box(margin=8)
        self.doc_choice = combo("Source or IR site")
        self.doc_choice.currentIndexChanged.connect(self.show_code)
        self.doc_choice.currentIndexChanged.connect(self.remember_doc)
        row.addWidget(self.doc_choice)
        self.doc_prev = button("prev", "Previous source or kernel", lambda: self.change_doc(-1))
        self.doc_next = button("next", "Next source or kernel", lambda: self.change_doc(1))
        row.addWidget(self.doc_prev)
        row.addWidget(self.doc_next)
        row.addWidget(help_button("source", "Source"))
        layout.addWidget(bar)
        self.filename = label("")
        self.filename.setWordWrap(True)
        self.filename.setMargin(8)
        layout.addWidget(self.filename)
        self.code = QPlainTextEdit()
        self.code.setFont(font(12, mono=True))
        self.code.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.code.setReadOnly(True)
        layout.addWidget(self.code, 1)

    def display(self, new_run, changed):
        self.docs = self.selection.documents.copy()
        if not self.docs:
            self.doc_choice.clear()
            self.code.clear()
            self.filename.clear()
            return
        preferred = self.config.get("document", "")
        match = next((j for j, doc in enumerate(self.docs) if doc.title == preferred), None)
        if match is None:
            path = self.config.get("document_path")
            match = next((j for j, doc in enumerate(self.docs) if doc.path == path), 0)
        self.populate_docs(match)

    def populate_docs(self, pos=0):
        with QSignalBlocker(self.doc_choice):
            self.doc_choice.clear()
            for doc in self.docs:
                self.doc_choice.addItem(doc.title)
            self.doc_choice.setCurrentIndex(pos)
        self.show_code(pos)

    def change_doc(self, delta):
        self.doc_choice.setCurrentIndex(self.doc_choice.currentIndex() + delta)

    def remember_doc(self, pos):
        if 0 <= pos < len(self.docs):
            doc = self.docs[pos]
            self.config.update(document=doc.title, document_path=doc.path)

    def show_code(self, pos):
        self.doc_prev.setEnabled(pos > 0)
        self.doc_next.setEnabled(0 <= pos < len(self.docs) - 1)
        if not 0 <= pos < len(self.docs):
            return
        doc = self.docs[pos]
        prefix = "Local TT-Metal checkout · version may differ  /  " if doc.kernel else ""
        self.filename.setText(prefix + doc.path)
        text = doc.read(self.selection.run.path)
        self.code.setPlainText(
            "\n".join(f"{n:4}   {s}" for n, s in enumerate(text.splitlines(), 1))
        )
        self.code.setExtraSelections([])
        block = self.code.document().findBlockByLineNumber(doc.line - 1)
        if block.isValid():
            selection = QTextEdit.ExtraSelection()
            selection.cursor = QTextCursor(block)
            selection.format.setBackground(QColor(SELECTED))
            selection.format.setProperty(QTextFormat.Property.FullWidthSelection, True)
            self.code.setExtraSelections([selection])
            self.code.setTextCursor(selection.cursor)
            self.code.centerCursor()

    def show_documents(self, docs):
        if docs[0] not in self.docs:
            self.docs.extend(docs)
        self.populate_docs(self.docs.index(docs[0]))
