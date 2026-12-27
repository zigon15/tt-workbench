"""Link observed options back to the dispatches in the current selection."""

import json

from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QMessageBox,
    QTabWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from tt_explorer.runs.dashboard import button, table
from tt_explorer.ui.controls import label
from tt_trace.bottlenecks import run_analysis
from tt_trace.reports import bundle


class Optimisations(QDialog):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.setWindowTitle("Optimisations")
        self.resize(1060, 640)
        layout = QVBoxLayout(self)
        layout.addWidget(
            label(
                "Selected measured dispatches · Whole-graph IR and compiler arguments · Double-click a row to inspect its first dispatch."
            )
        )
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        run = host.run
        self.report = run_analysis(run, host.indices)
        for key, title in (
            ("settings", "Optimisations"),
            ("bottlenecks", "Bottlenecks"),
            ("layer_costs", "Layers"),
            ("spans", "Device span"),
            ("dispatches", "Dispatch evidence"),
            ("ir_counts", "Compiler IR"),
            ("resolved", "Compiler arguments"),
        ):
            self.add(key, title)
        footer = QHBoxLayout()
        layout.addLayout(footer)
        button(footer, "Export…", self.export)
        footer.addStretch()
        button(footer, "Close", self.accept)

    def add(self, key, title):
        rows = self.report[key]
        fields = list(rows[0]) if rows else []
        tree = table([k.replace("_", " ").capitalize() for k in fields])
        self.tabs.addTab(tree, title)
        if not rows:
            tree.addTopLevelItem(QTreeWidgetItem(["No evidence available"]))
            return
        for row in rows:
            values = [
                json.dumps(row[f], ensure_ascii=False)
                if isinstance(row[f], (list, dict))
                else str(row[f])
                if row[f] is not None
                else "—"
                for f in fields
            ]
            item = QTreeWidgetItem(values)
            for i, text in enumerate(values):
                item.setToolTip(i, text)
            tree.addTopLevelItem(item)
        tree.itemDoubleClicked.connect(
            lambda item, _: self.jump(rows[tree.indexOfTopLevelItem(item)])
        )
        for i in range(len(fields)):
            tree.resizeColumnToContents(i)
            tree.setColumnWidth(i, min(360, max(80, tree.columnWidth(i))))

    def jump(self, row):
        ids = row.get("event_ids") or [row.get("event_id")]
        for pos, index in enumerate(self.host.indices):
            if self.host.run.events[index]["id"] in ids:
                self.accept()
                self.host.seek(pos)
                return

    def export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export analysis", "optimisations.zip", "ZIP (*.zip)"
        )
        if path:
            try:
                bundle(path, self.report, self.report.keys())
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Cannot export", str(exc))
