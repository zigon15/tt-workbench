"""Inspect comparable groups, pin controls and reuse exact configurations."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QSpinBox,
    QTreeWidgetItem,
    QVBoxLayout,
)

from tt_explorer.ui.controls import label
from tt_explorer.ui.formatting import value
from tt_trace.artifacts import save
from tt_trace.benchmarks import xla_mode_label
from tt_trace.campaigns import campaigns
from tt_trace.leaderboard import export, leaderboard, pin, preset
from tt_trace.patches import selection_label

from .dashboard import button, table


class Leaderboard(QDialog):
    def __init__(self, page):
        super().__init__(page)
        self.host = page.host
        self.output = page.host.output
        self.setWindowTitle("Optimisation leaderboard")
        self.resize(1150, 640)
        layout = QVBoxLayout(self)
        filters = QHBoxLayout()
        layout.addLayout(filters)
        self.scope = QComboBox()
        self.scope.addItem("All campaigns", None)
        for state in campaigns(self.output):
            self.scope.addItem(state["name"], state["id"])
        filters.addWidget(self.scope)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Model, size, mode, fidelity, variant or group…")
        filters.addWidget(self.search, 1)
        self.excluded = QCheckBox("Show excluded")
        filters.addWidget(self.excluded)
        filters.addWidget(QLabel("Target reduction"))
        self.target = QSpinBox()
        self.target.setRange(0, 100)
        self.target.setSuffix("%")
        self.target.setValue(90)
        filters.addWidget(self.target)
        button(filters, "Refresh", self.reload)
        self.results = table(
            [
                "Workload",
                "Variant",
                "Group",
                "Trace",
                "Build",
                "Rank",
                "Span (cycles)",
                "Saved %",
                "vs standard %",
                "Target cycles",
                "Remaining",
                "Checks",
                "Calls",
                "Capture (s)",
                "Peak RSS (MiB)",
                "Min",
                "Max",
                "Relative L2",
                "Host ns",
                "Packing ns",
                "Gradient",
                "Fallbacks",
            ]
        )
        self.results.setColumnWidth(1, 245)
        layout.addWidget(self.results)
        self.details = label("")
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.details)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.buttons = {}
        for k, name in (
            ("open", "Open trace"),
            ("compare", "Compare"),
            ("baseline", "Pin baseline"),
            ("preferred", "Prefer"),
            ("preset", "Save preset…"),
            ("rerun", "Rerun…"),
            ("confirm", "Confirm…"),
            ("export", "Export…"),
        ):
            self.buttons[k] = button(actions, name, lambda _, key=k: self.action(key))
        self.results.currentItemChanged.connect(self.selected)
        self.results.itemDoubleClicked.connect(lambda *_: self.action("open"))
        self.scope.currentIndexChanged.connect(self.reload)
        self.target.valueChanged.connect(self.reload)
        self.search.textChanged.connect(self.filter)
        self.excluded.toggled.connect(self.filter)
        self.reload()

    def reload(self, *_):
        self.rows = leaderboard(
            self.output,
            campaign=self.scope.currentData(),
            target=self.target.value(),
            include_excluded=True,
        )
        self.filter()

    def filter(self, *_):
        self.results.clear()
        self.visible = []
        for r in self.rows:
            if r["excluded"] and not self.excluded.isChecked():
                continue
            title = f"{r['model']} {r['size']} · {r['mode']} · {r['precision']} · {r['fidelity'] or 'default'}"
            if executor := xla_mode_label(r["workload"]):
                title += f" · {executor}"
            cells = [
                title,
                ("★ " if r["preferred"] else "") + (r["variant"] or "default"),
                r["group"][:9],
                r["capture"],
                selection_label(r["patch_categories"]) or "Standard",
                *[
                    value(r[k])
                    for k in (
                        "rank",
                        "span_cycles",
                        "baseline_saved_pct",
                        "native_saved_pct",
                        "target_cycles",
                        "remaining_cycles",
                    )
                ],
                ", ".join(r["excluded"]) or "Pass",
                value(r["calls"]),
                value(r["elapsed_s"]),
                value(r["peak_host_rss_bytes"] / 2**20 if r["peak_host_rss_bytes"] else None),
                value(r["min"]),
                value(r["max"]),
                str(r["max_relative_l2"] if r["max_relative_l2"] is not None else "—"),
                value(r["host_ns"]),
                value(r["packing_ns"]),
                r["training_quality"] or "—",
                str(len(r["fallbacks"])) if r["fallbacks"] is not None else "—",
            ]
            if not all(
                t in (" ".join(cells) + " " + r["run_id"]).lower()
                for t in self.search.text().lower().split()
            ):
                continue
            self.visible.append(r)
            item = QTreeWidgetItem(cells)
            item.setToolTip(0, title)
            self.results.addTopLevelItem(item)
        self.results.setCurrentItem(self.results.topLevelItem(0))
        self.selected()

    def selected(self, *_):
        item = self.results.currentItem()
        row = self.visible[self.results.indexOfTopLevelItem(item)] if item else None
        self.row = row
        self.details.setText(
            f"{row['run_id']} · {', '.join(row['excluded']) or 'Eligible'}\n"
            f"Baseline: {row['baseline_id'] or 'none'} · Build: {row['build_id'] or 'unknown'}\n"
            f"{xla_mode_label(row['workload']) or row['workload'].get('execution', '')} · Requested: {row['settings']}"
            if row
            else "No matching results"
        )
        for key, b in self.buttons.items():
            b.setEnabled(bool(row and (not row["excluded"] or key in ("open", "export"))))
        self.buttons["compare"].setEnabled(
            bool(row and row["rank"] and row["baseline_id"] and row["baseline_id"] != row["run_id"])
        )
        self.buttons["confirm"].setEnabled(
            bool(row and row["rank"] and row["suite"] and row["capture"] == "screen")
        )
        self.buttons["baseline"].setText("Toggle baseline")
        self.buttons["preferred"].setText("Unprefer" if row and row["preferred"] else "Prefer")

    def action(self, key):
        r = self.row
        try:
            if key in ("baseline", "preferred"):
                pin(self.output, r, key)
                index = self.results.indexOfTopLevelItem(self.results.currentItem())
                self.reload()
                self.results.setCurrentItem(self.results.topLevelItem(index))
            elif key in ("preset", "export"):
                file, _ = QFileDialog.getSaveFileName(
                    self, "Save results", "leaderboard.zip" if key == "export" else "winner.json"
                )
                if file:
                    if key == "preset":
                        save(Path(file), preset(r))
                    else:
                        export(self.visible, file)
            elif key in ("rerun", "confirm"):
                data = preset(r)
                if key == "confirm":
                    from profiler.sweeps import confirmation

                    data = confirmation(self.output / "suites" / r["suite"])
                self.accept()
                self.host.profile.configure("duplicate", data)
            else:
                self.accept()
                self.host.select_run(Path(r["path"]))
                if key == "compare":
                    base = next(x for x in self.rows if x["run_id"] == r["baseline_id"])
                    self.host.compare_operations(Path(base["path"]))
        except (OSError, ValueError, ImportError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "Leaderboard", str(exc))
