"""Inspect an existing run against a baseline without changing the active workspace."""

from pathlib import Path

from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from tt_explorer.analysis.comparison import compare_runs
from tt_explorer.analysis.data import Run, run_choices
from tt_explorer.exports.comparison import export_comparison
from tt_explorer.ui.controls import combo
from tt_explorer.views.performance import number
from tt_trace.artifacts import run_id


class CompareJob(QThread):
    def __init__(self, path, candidate, filters):
        super().__init__()
        self.path, self.candidate, self.filters = path, candidate, filters
        self.error = self.result = None

    def run(self):
        try:
            baseline = Run(self.path, link_capacity=self.candidate.link_capacity)
            self.result = compare_runs(baseline, self.candidate, self.filters)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError) as exc:
            self.error = str(exc)


def table(tabs, title, headers):
    tree = QTreeWidget()
    tree.setHeaderLabels(headers)
    tree.setAlternatingRowColors(True)
    tree.setRootIsDecorated(title == "Operations")
    tree.setUniformRowHeights(True)
    tabs.addTab(tree, title)
    return tree


def metric_item(parent, row):
    coverage = "  →  ".join(
        f"{row[side + '_covered']} / {row[side + '_calls']}" for side in ("baseline", "candidate")
    )
    values = [number(row[k]) for k in ("baseline", "candidate", "delta")]
    if row["delta"] is not None and row["delta"] > 0:
        values[2] = "+" + values[2]
    if row["delta_unit"] == "pp" and row["delta"] is not None:
        values[2] += " pp"
    item = QTreeWidgetItem(parent, [row["label"], row["unit"], *values, coverage])
    for col in range(2, 6):
        item.setTextAlignment(col, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)


class CompareDialog(QDialog):
    def __init__(self, host, baseline=None):
        super().__init__(host)
        self.setWindowTitle("Compare profiles")
        self.resize(880, 610)
        self.candidate = host.run
        self.filters = host.selection.filters.copy()
        self.job = self.report = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"Candidate   ·   {run_id(host.run.path)}"))
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(QLabel("Baseline"))
        self.choice = combo("Baseline capture")
        row.addWidget(self.choice, 1)
        runs = [
            (p, m)
            for p, m in run_choices(host.output)
            if p != host.run.path and m.get("status") != "running"
        ]
        for path, meta in sorted(
            runs, key=lambda pair: pair[1].get("experiment") != host.run.meta["experiment"]
        ):
            self.choice.addItem(
                f"{meta.get('name') or meta.get('profile', {}).get('name') or meta['experiment']} · {run_id(path)}",
                path,
            )
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse)
        row.addWidget(browse)
        self.filtered = QCheckBox("Apply current filters to both runs")
        active = any(v not in (None, "") for v in self.filters.values())
        self.filtered.setChecked(active)
        self.filtered.setEnabled(active)
        self.filtered.setToolTip(str(self.filters))
        layout.addWidget(self.filtered)
        self.note = QLabel("Choose a saved baseline or browse to its run folder.")
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        headers = ["Metric", "Unit", "Baseline", "Candidate", "Change", "Coverage · calls"]
        self.metrics = table(tabs, "Totals", headers)
        self.groups = table(tabs, "Operations", headers)
        self.changes = table(tabs, "Settings", ["Changed setting", "Baseline", "Candidate"])
        self.layers = table(
            tabs,
            "Layers",
            [
                "Layer",
                "Phase",
                "Before (cycles)",
                "After",
                "Change",
                "Δ calls",
                "Δ kernels",
                "Δ payload (B)",
                "Δ layouts",
                "Δ reshards",
                "Δ compute",
                "Δ movement",
                "Before settings",
                "After settings",
            ],
        )
        self.compiler = table(
            tabs, "Compiler IR", ["Operation", "Baseline count", "Candidate count"]
        )
        footer = QHBoxLayout()
        layout.addLayout(footer)
        footer.addWidget(QLabel("Change = candidate − baseline    ·    pp = percentage points"))
        footer.addStretch()
        self.export = QPushButton("Export comparison…")
        self.export.setEnabled(False)
        self.export.clicked.connect(self.save)
        footer.addWidget(self.export)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        if baseline:
            index = self.choice.findData(baseline)
            if index < 0:
                self.choice.addItem(str(baseline), baseline)
                index = self.choice.count() - 1
            self.choice.setCurrentIndex(index)
        self.choice.currentIndexChanged.connect(self.refresh)
        self.filtered.toggled.connect(self.refresh)
        self.refresh()

    def browse(self):
        path = QFileDialog.getExistingDirectory(self, "Open baseline run")
        if path:
            self.choice.addItem(Path(path).name, Path(path))
            self.choice.setCurrentIndex(self.choice.count() - 1)

    def refresh(self):
        if not self.choice.currentData() or self.job:
            return
        for tree in (self.metrics, self.groups, self.changes, self.layers, self.compiler):
            tree.clear()
        self.note.setText("Comparing captures…")
        self.export.setEnabled(False)
        self.job = CompareJob(
            self.choice.currentData(),
            self.candidate,
            self.filters if self.filtered.isChecked() else {},
        )
        self.job.finished.connect(self.display)
        self.job.start()

    def display(self):
        job, self.job = self.job, None
        job.deleteLater()
        if job.path != self.choice.currentData() or job.filters != (
            self.filters if self.filtered.isChecked() else {}
        ):
            self.refresh()
            return
        if not job.result:
            self.note.setText(job.error or "Comparison failed")
            return
        self.report = job.result
        checks = [
            "passed" if self.report[k]["numeric_pass"] else "failed or unavailable"
            for k in ("baseline", "candidate")
        ]
        self.note.setText(
            f"Numerical checks: {checks[0]} → {checks[1]}.  " + " ".join(self.report["warnings"])
        )
        for row in self.report["metrics"]:
            metric_item(self.metrics, row)
        groups = {}
        for row in self.report["groups"]:
            key = row["layer"], row["phase"], row["operation"]
            if key not in groups:
                groups[key] = QTreeWidgetItem(self.groups, [" · ".join(key)])
                groups[key].setFirstColumnSpanned(True)
            metric_item(groups[key], row)
        for row in self.report["settings"]:
            QTreeWidgetItem(self.changes, [str(x) if x is not None else "—" for x in row.values()])
        for row in self.report["layer_changes"]:
            values = [
                row["layer"],
                row["phase"],
                *[
                    number(row[k])
                    for k in (
                        "before_cycles",
                        "after_cycles",
                        "delta_cycles",
                        "delta_calls",
                        "delta_kernels",
                        "delta_payload_bytes",
                        "delta_layout_calls",
                        "delta_reshards",
                        "delta_compute_cycles",
                        "delta_data_movement_cycles",
                    )
                ],
                *["; ".join(row[key] or []) for key in ("before_settings", "after_settings")],
            ]
            item = QTreeWidgetItem(self.layers, values)
            for col, text in enumerate(values):
                item.setToolTip(col, text)
        for row in self.report["ir_changes"]:
            QTreeWidgetItem(
                self.compiler, [row["operation"], str(row["before"]), str(row["after"])]
            )
        for tree in (self.metrics, self.groups, self.changes):
            for col in range(tree.columnCount()):
                tree.resizeColumnToContents(col)
                tree.setColumnWidth(col, max(tree.columnWidth(col), 245 if col == 0 else 95))
        self.export.setEnabled(True)

    def save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export comparison", "comparison.zip", "ZIP (*.zip)"
        )
        if path:
            try:
                export_comparison(self.report, path)
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Cannot export comparison", str(exc))

    def done(self, result):
        if self.job:
            self.job.finished.disconnect(self.display)
            self.job.wait()
        super().done(result)
