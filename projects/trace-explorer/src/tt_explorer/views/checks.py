"""Checks view for the trace workspace."""

import json

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QTextCursor
from PySide6.QtWidgets import (
    QComboBox,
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
from tt_explorer.ui.style import AMBER, BG, ERROR, PANEL, SUB, TEAL, font
from tt_explorer.views.inspector import RunStatus
from tt_trace.checks import FAILURE_COUNTS

COLORS = {"pass": TEAL, "warning": AMBER, "fail": ERROR}
METRICS = [
    ("cosine_similarity", "Cosine"),
    ("norm_ratio", "Norm ratio"),
    ("sign_disagreement_pct", "Sign flips %"),
]
TENSORS = [
    ("step", "Step"),
    ("tensor", "Tensor"),
    ("max_abs", "Max abs"),
    ("relative_l2", "Rel. L2"),
    ("pass", "Strict"),
    *METRICS,
    ("gradient_quality", "Gradient"),
    ("mask_changes", "Mask changes"),
    ("gate_errors", "Gate errors"),
    ("mask_error_pct", "Error at changed masks %"),
    *((f"cpu_{key}", key.capitalize()) for key in FAILURE_COUNTS),
]
STEPS = [
    ("step", "Step"),
    ("training_quality", "Quality"),
    *METRICS,
    ("worst_cosine", "Min cosine"),
    ("worst_tensor", "Lowest cosine parameter"),
]


class CheckItem(QTableWidgetItem):
    def __init__(self, key, value):
        self.value = value
        if key == "pass" and value is not None:
            value = "pass" if value else "fail"
        if isinstance(value, float):
            text = f"{value:.10g}" if key == "cosine_similarity" else f"{value:.6g}"
        elif key in ("training_quality", "gradient_quality", "pass") and value:
            text = value.capitalize()
            self.value = {"fail": 0, "warning": 1, "pass": 2}.get(value)
        else:
            text = "—" if value is None else str(value)
        super().__init__(text)
        if key in ("training_quality", "gradient_quality", "pass"):
            self.setForeground(QColor(COLORS.get(value, SUB)))
        elif key not in ("tensor", "worst_tensor"):
            self.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other):
        if self.value is None or other.value is None:
            order = self.tableWidget().horizontalHeader().sortIndicatorOrder()
            descending = order == Qt.SortOrder.DescendingOrder
            return (self.value is None if descending else other.value is None) and (
                self.value != other.value
            )
        return self.value < other.value


class CheckTable(QTableWidget):
    def __init__(self, columns):
        super().__init__(0, len(columns))
        self.columns = columns
        self.setHorizontalHeaderLabels([title for _, title in columns])
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(25)
        self.setShowGrid(False)
        self.setStyleSheet(
            f"QTableWidget {{ background: {BG}; alternate-background-color: {PANEL}; }}"
            "QHeaderView::section { padding: 3px; }"
        )
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setStretchLastSection(True)
        self.setHorizontalScrollMode(QTableWidget.ScrollMode.ScrollPerPixel)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.setAlternatingRowColors(True)
        self.horizontalHeader().setSortIndicator(0, Qt.SortOrder.AscendingOrder)

    def populate(self, rows):
        self.setSortingEnabled(False)
        self.setRowCount(len(rows))
        for index, row in enumerate(rows):
            tip = json.dumps(row, indent=2)
            for col, (key, _) in enumerate(self.columns):
                item = CheckItem(key, row.get(key))
                item.setToolTip(tip)
                self.setItem(index, col, item)
        self.setSortingEnabled(True)
        self.scrollToTop()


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
        self.reference = QComboBox()
        self.reference.setAccessibleName("Compare elementwise CPU failures with a saved run")
        self.reference.setToolTip(
            "New and resolved failures compare both runs with the same CPU values. "
            "Worsened and unchanged are subsets of persistent failures."
        )
        self.reference.currentIndexChanged.connect(self.change_reference)
        layout.addWidget(self.reference)
        self.quality = label("")
        layout.addWidget(self.quality)
        self.gradient_steps = CheckTable(STEPS)
        self.gradient_steps.setAccessibleName("Parameter gradients by step")
        layout.addWidget(self.gradient_steps)
        self.checks = CheckTable(TENSORS)
        self.checks.setAccessibleName("Tensor checks")
        self.checks.setMinimumHeight(140)
        layout.addWidget(self.checks, 2)
        self.output_log = QPlainTextEdit()
        self.output_log.setReadOnly(True)
        self.output_log.setFont(font(11, mono=True))
        layout.addWidget(self.output_log, 1)

    def change_reference(self):
        run = self.selection.run
        if run:
            run.failure_reference = self.reference.currentData()
            self.display(False, True)

    def display(self, new_run, changed):
        if not (new_run or changed):
            return
        run = self.selection.run
        if new_run or not run:
            self.reference.blockSignals(True)
            self.reference.clear()
            if run and run.failure_comparisons:
                self.reference.addItem("CPU failure changes · Off", None)
                for name in run.failure_comparisons:
                    self.reference.addItem(f"CPU failure changes vs {name}", name)
                self.reference.setCurrentIndex(
                    max(0, self.reference.findData(run.failure_reference))
                )
            self.reference.setVisible(bool(self.reference.count()))
            self.reference.blockSignals(False)
        if not run:
            self.checks.setRowCount(0)
            self.gradient_steps.setRowCount(0)
            self.gradient_steps.hide()
            self.quality.hide()
            self.check_title.setText("No run selected")
            self.output_log.clear()
            return
        meta = run.meta
        results = run.selected_checks(self.selection.indices if self.selection.filters else None)
        rows, steps = results["checks"], results["gradient_steps"]
        precision = meta.get("reference_precision", "float32")
        title = meta.get("error") or (
            f"CPU reference ({PRECISIONS.get(precision, precision)})   /   "
            f"{RunStatus.summary(run)[0]} across the run"
        )
        if len(rows) != len(run.checks):
            title += f"   /   {len(rows)} shown"
        if meta.get("probe_relu"):
            title += f"   /   ReLU diagnostics: {meta['probe_relu']} · excluded from rankings"
        if meta.get("probe_batchnorm"):
            title += f"   /   BatchNorm diagnostics: {meta['probe_batchnorm']} · local: uses device inputs"
        self.check_title.setText(title)
        status = results["training_quality"]
        self.quality.setVisible(bool(steps))
        self.quality.setText(
            f"Training quality (provisional) · {(status or 'unavailable').capitalize()}"
        )
        self.quality.setStyleSheet(f"color: {COLORS.get(status, SUB)}; font-weight: 600")
        self.quality.setToolTip(json.dumps(results["gradient_limits"], indent=2))
        self.gradient_steps.setVisible(bool(steps))
        self.gradient_steps.populate(steps)
        header = self.gradient_steps.horizontalHeader().sizeHint().height()
        height = self.gradient_steps.verticalHeader().defaultSectionSize()
        self.gradient_steps.setFixedHeight(header + min(len(steps), 3) * height + 6)
        for column, (key, _) in enumerate(TENSORS[5:], 5):
            if key == "cosine_similarity":
                self.checks.setColumnHidden(column, not any(key in row for row in rows))
                continue
            if key.startswith("cpu_"):
                self.checks.setColumnHidden(column, not run.failure_reference)
                continue
            probe = key in ("mask_changes", "gate_errors", "mask_error_pct")
            self.checks.setColumnHidden(column, not (meta.get("probe_relu") if probe else steps))
        self.checks.populate(rows)
        if new_run:
            log = "setup" if meta.get("stage") == "setup" else "worker"
            self.output_log.setPlainText(Document(log, f"logs/{log}.log").read(run.path))
            self.output_log.moveCursor(QTextCursor.MoveOperation.End)
