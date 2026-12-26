"""Checks view for the trace workspace."""

import json

from PySide6.QtGui import QColor, QTextCursor
from PySide6.QtWidgets import (
    QHeaderView,
    QPlainTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.analysis.data import Document
from tt_explorer.profiling.help import PRECISIONS
from tt_explorer.ui.controls import box, label
from tt_explorer.ui.help import help_button
from tt_explorer.ui.style import ERROR, TEXT, font
from tt_explorer.views.inspector import RunStatus


class ChecksView(QWidget):
    def __init__(self, selection, config):
        super().__init__()
        self.selection = selection
        self.config = config
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        self.check_title = label("", "heading")
        self.check_title.setWordWrap(True)
        head, row = box(spacing=5)
        row.addWidget(self.check_title, 1)
        row.addWidget(help_button("checks", "Checks"))
        layout.addWidget(head)
        self.checks = QTableWidget(0, 5)
        self.checks.setHorizontalHeaderLabels(["Step", "Tensor", "Max abs", "Rel. L2", "Check"])
        self.checks.verticalHeader().hide()
        self.checks.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.checks.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.checks.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.checks.setMinimumHeight(140)
        layout.addWidget(self.checks)
        self.output_log = QPlainTextEdit()
        self.output_log.setReadOnly(True)
        self.output_log.setFont(font(11, mono=True))
        layout.addWidget(self.output_log)

    def display(self, new_run, changed):
        if not new_run:
            return
        if not self.selection.run:
            self.checks.setRowCount(0)
            self.check_title.setText("No run selected")
            self.output_log.clear()
            return
        meta = self.selection.run.meta
        precision = meta.get("reference_precision", "float32")
        title = meta.get("error") or (
            f"CPU reference ({PRECISIONS.get(precision, precision)})   /   "
            f"{RunStatus.summary(self.selection.run)[0]}"
        )
        self.check_title.setText(title)
        self.checks.setRowCount(len(self.selection.run.checks))
        for row, check in enumerate(self.selection.run.checks):
            fields = [
                str(check["step"]),
                check["tensor"],
                *(f"{check[k]:.4g}" if k in check else "—" for k in ("max_abs", "relative_l2")),
                "Pass" if check["pass"] else "Fail",
            ]
            for col, value in enumerate(fields):
                cell = QTableWidgetItem(value)
                cell.setToolTip(json.dumps(check, indent=2))
                if col == 4:
                    cell.setForeground(QColor(TEXT if check["pass"] else ERROR))
                self.checks.setItem(row, col, cell)
        log = "setup" if self.selection.run.meta.get("stage") == "setup" else "worker"
        self.output_log.setPlainText(Document(log, f"logs/{log}.log").read(self.selection.run.path))
        self.output_log.moveCursor(QTextCursor.MoveOperation.End)
