"""Multi-value compiler controls and an ordinary editable suite preview."""

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QPlainTextEdit,
    QTreeWidgetItem,
    QVBoxLayout,
)

from tt_explorer.profiling.help import XLA_MODE_HELP, XLA_MODE_LABEL
from tt_explorer.runs.dashboard import button, table
from tt_explorer.ui.controls import label
from tt_trace.artifacts import load, save, validate_variant
from tt_trace.benchmarks import XLA_MODES


class SweepDialog(QDialog):
    def __init__(self, parent, data):
        from profiler.sweeps import SWEEPS

        super().__init__(parent)
        self.data = data
        self.output = parent.output
        self.setWindowTitle("Design compiler sweep")
        self.resize(900, 710)
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        layout.addLayout(header)
        self.mode = QComboBox()
        for title, key in (
            ("One setting at a time", "one"),
            ("All combinations", "all"),
            ("Explicit variants", "explicit"),
            ("Template", "template"),
        ):
            self.mode.addItem(title, key)
        header.addWidget(self.mode)
        self.template = QComboBox()
        self.template.addItems(SWEEPS)
        header.addWidget(self.template)
        self.screen = QCheckBox("Screen · 1 warm-up + 1 measured step")
        self.screen.setChecked(True)
        header.addWidget(self.screen)
        button(header, "Preview", self.preview)
        self.axes = table(["Setting", "Values to try"])
        self.axes.setColumnWidth(0, 325)
        self.axes.setRootIsDecorated(True)
        self.inputs = {}
        options = {
            "tt_mode": {
                "label": XLA_MODE_LABEL,
                "help": XLA_MODE_HELP,
                "choices": parent.catalog["choices"]["tt_mode"],
            },
            **parent.catalog["optimizations"],
        }
        for name, option in options.items():
            group = QTreeWidgetItem([option["label"], option.get("requires_patch") or ""])
            group.setToolTip(0, option.get("help", ""))
            self.axes.addTopLevelItem(group)
            self.inputs[name] = []
            for value in [None, *option["choices"]]:
                text = "Compiler default" if value is None else str(value)
                if name == "tt_mode":
                    text = XLA_MODES.get(value, "Profile default (metadata)")
                item = QTreeWidgetItem([text])
                item.setCheckState(0, Qt.CheckState.Unchecked)
                group.addChild(item)
                self.inputs[name].append((value, item))
        self.explicit = QPlainTextEdit(
            '[{"variant":"control"}, {"variant":"native","conv_multiply_fusion":true}]'
        )
        layout.addWidget(self.axes, 2)
        layout.addWidget(self.explicit, 1)
        self.summary = label("Select values, then preview.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.rows = table(["Variant", "Status", "Settings or reason"])
        self.rows.setColumnWidth(0, 280)
        layout.addWidget(self.rows, 1)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        button(actions, "Save suite…", lambda: self.write(False))
        button(actions, "Add to campaign…", lambda: self.write(True))
        actions.addStretch()
        button(actions, "Cancel", self.reject)
        button(actions, "Use variants", self.accept)
        self.mode.currentIndexChanged.connect(self.changed)
        self.axes.itemChanged.connect(self.changed)
        self.template.currentIndexChanged.connect(self.changed)
        self.screen.toggled.connect(self.changed)
        self.explicit.textChanged.connect(self.changed)
        self.changed()

    def changed(self, *_):
        self.result_data = None
        mode = self.mode.currentData()
        self.axes.setVisible(mode in ("one", "all"))
        self.explicit.setVisible(mode == "explicit")
        self.template.setVisible(mode == "template")
        self.rows.clear()
        self.summary.setText("Preview to check compatibility, duration and storage.")

    def preview(self):
        from profiler.matrix import preview

        self.rows.clear()
        try:
            mode = self.mode.currentData()
            spec = {"mode": mode, "screen": self.screen.isChecked()}
            if mode == "explicit":
                spec["variants"] = json.loads(self.explicit.toPlainText())
            elif mode == "template":
                spec["templates"] = [self.template.currentText()]
            else:
                spec["axes"] = {
                    k: vals
                    for k, items in self.inputs.items()
                    if (vals := [v for v, i in items if i.checkState(0) == Qt.CheckState.Checked])
                }
            result = preview(self.data, spec, self.output)
            rows = result["suite"]["profiles"]
            for p in rows:
                description = ", ".join(f"{k}={p[k]}" for k in self.inputs if k in p)
                item = QTreeWidgetItem([p["variant"], "Eligible", description])
                item.setToolTip(2, description)
                self.rows.addTopLevelItem(item)
            for p in result["rejected"]:
                self.rows.addTopLevelItem(QTreeWidgetItem([p["variant"], "Excluded", p["reason"]]))
            cost = result["estimate"] or {}
            seconds = cost.get("seconds")
            size = cost.get("bytes")
            self.summary.setText(
                f"{len(rows)} of {result['generated']} eligible · estimated duration "
                + (f"{seconds}s" if seconds is not None else "unknown")
                + " · storage "
                + (f"{size / 2**30:.2f} GiB" if size else "unknown")
            )
            self.result_data = result if rows else None
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.summary.setText(str(exc))
            self.result_data = None

    def write(self, campaign):
        if not self.result_data:
            self.preview()
        if not self.result_data:
            return
        try:
            data = self.result_data["suite"]
            if campaign:
                from PySide6.QtWidgets import QInputDialog

                from profiler.campaign import validate

                name, _ = QFileDialog.getOpenFileName(
                    self, "Append to existing campaign", "", "JSON (*.json)"
                )
                if not name:
                    return
                validate(name, self.output)
                config = load(Path(name))
                key, ok = QInputDialog.getText(self, "Add suite", "Unique stage ID")
                if not ok:
                    return
                validate_variant(key)
                if any(s["id"] == key for s in config["stages"]):
                    raise ValueError("Duplicate stage ID")
                config["stages"].append({"id": key, "config": data})
                data = config
            else:
                name, _ = QFileDialog.getSaveFileName(
                    self, "Save suite", "sweep.json", "JSON (*.json)"
                )
            if name:
                save(Path(name), data)
                self.summary.setText(f"Saved {name}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.summary.setText(str(exc))

    def accept(self):
        if not self.result_data:
            self.preview()
            return
        super().accept()
