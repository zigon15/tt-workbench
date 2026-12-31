"""Runs, matched comparisons and history. Load full traces only on request."""

from collections import Counter

from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.analysis.history import catalogue, read_entry
from tt_explorer.exports.history import export_history
from tt_explorer.profiling.help import FIDELITIES
from tt_explorer.runs.availability import CapturedData
from tt_explorer.runs.menu import can_change, model_menu, remove_runs, review_history, run_menu
from tt_explorer.runs.store import check_entry
from tt_explorer.runs.trend import Trend
from tt_explorer.ui.formatting import value
from tt_explorer.ui.style import AMBER, ERROR, SUB, TEAL, font
from tt_trace.artifacts import SuiteRerun, load, suite_for_run, suite_profile
from tt_trace.benchmarks import METRICS, metric, xla_mode_label
from tt_trace.history import capture_change
from tt_trace.layout import read_stores


def regression_summary(entry):
    """Keep standalone checks separate from the suite's model and timing results."""
    if not entry.suite:
        return "", ""
    # Retrying only the operators must not hide a failed compiler check.
    latest = {}
    details = []
    for path in sorted((entry.path / "regressions").glob("*/report.json"), reverse=True):
        try:
            report = load(path)
            if (
                report["suite_id"] != entry.path.name
                or report["build_id"] != entry.meta["provenance"]["build_id"]
            ):
                return "Regression build differs", str(path)
            if report["status"] in ("running", "incomplete"):
                if not report["only"]:
                    return f"Regressions: {report['status']}", str(path)
                latest.setdefault(report["only"], report["status"])
                details.append(str(path))
                continue
            rows = [row for row in report["checks"] if row["kind"] not in latest]
            for row in rows:
                kind = row["kind"]
                latest.setdefault(kind, "passed")
                if not row["passed"]:
                    latest[kind] = "failed"
                details.append(f"{row['name']}: {'passed' if row['passed'] else 'failed'}")
            if rows:
                details.append(str(path))
            if not report["only"]:
                break
        except (OSError, KeyError, TypeError, ValueError):
            return "Regression report unavailable", str(path)
    if not latest:
        return "", ""
    summary = ", ".join(f"{k} {v}" for k, v in sorted(latest.items()))
    return f"Regressions: {summary}", "\n".join(details)


def button(layout, text, callback):
    control = QPushButton(text)
    control.clicked.connect(callback)
    layout.addWidget(control)
    return control


def table(headers):
    tree = QTreeWidget()
    tree.setHeaderLabels(headers)
    tree.setRootIsDecorated(False)
    tree.setAlternatingRowColors(True)
    tree.setUniformRowHeights(True)
    tree.setMinimumHeight(126)
    for i, width in enumerate((180, 200, 110, 115, 120, 140, 110, 106)):
        if i < len(headers):
            tree.setColumnWidth(i, width)
    return tree


class RunsPage(QScrollArea):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.hide()
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        self.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(18, 12, 18, 16)
        layout.setSpacing(10)
        self.rows = []
        filters, buttons = self.paired_row(layout, minimum=1380)
        top, search = self.paired_row(filters, minimum=740)
        actions, launch = self.paired_row(buttons, minimum=740)
        title = QLabel("Runs")
        title.setFont(font(21, True))
        top.addWidget(title)
        self.history = QComboBox()
        self.history.setAccessibleName("History")
        self.scopes = {
            "benchmark": "Performance",
            "verification": "Verification",
            "experiments": "Experiments",
            "diagnostic": "Diagnostics",
            "": "All runs",
            "unclassified": "Unclassified",
        }
        for scope, label in self.scopes.items():
            self.history.addItem(label, scope)
        default = "benchmark"
        self.preference = (
            host.settings.value("runs/history", default) if host.settings is not None else default
        )
        self.history.setCurrentIndex(max(0, self.history.findData(self.preference)))
        top.addWidget(self.history)
        self.model_filter = QComboBox()
        self.model_filter.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.model_filter.setMinimumContentsLength(11)
        self.model_filter.setAccessibleName("Filter runs by model")
        self.model_filter.setToolTip("Show runs containing this model and select it in the chart.")
        self.model_filter.currentIndexChanged.connect(self.filter)
        top.addWidget(self.model_filter)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search models, patches, commits, branches, status…")
        self.search.setClearButtonEnabled(True)
        search.addWidget(self.search, 1)
        self.kind = QComboBox()
        for label, key in (
            ("All types", ""),
            ("Suites", "suite"),
            ("Single", "single"),
            ("Archived", "archived"),
            ("Unarchived", "full"),
        ):
            self.kind.addItem(label, key)
        search.addWidget(self.kind)
        self.dirty = QCheckBox("Dirty only")
        search.addWidget(self.dirty)
        self.refresh_button = button(actions, "Refresh", lambda: self.reload(keep_filters=True))
        self.review = QPushButton("Review")
        actions.addWidget(self.review)
        review = QMenu(self.review)
        review.addAction("Review history…", lambda: review_history(self))
        review.addAction("Review storage…", self.show_storage)
        self.review.setMenu(review)
        self.review.setToolTip(
            "Review inferred categories or inspect capture sizes and archive protections"
        )
        self.campaigns = button(actions, "Benchmarks…", self.show_campaigns)
        self.campaigns.setToolTip("Choose a benchmark tier or manage custom campaigns")
        self.leaderboard = button(launch, "Leaderboard…", self.show_leaderboard)
        self.open_folder = button(launch, "Open folder…", host.open_folder)
        self.open_folder.setToolTip("Open a saved run or suite · Ctrl+O")
        self.new_run = button(launch, "New run…", host.profile.primary)
        self.new_run.setToolTip("Create a profile · Ctrl+N")
        self.new_run.setStyleSheet(f"color:{TEAL};font-weight:600")
        self.runs = table(
            [
                "Started · local",
                "Name",
                "Backend",
                "Result",
                "Workbench",
                "TT-Metal",
                "Models",
                "Source",
                "Storage",
                "Purpose",
                "Median",
                "vs previous",
                "vs baseline",
                "Range",
            ]
        )
        self.runs.setAccessibleName("Profiling runs")
        for position, column in enumerate((4, 10, 11, 12, 13), start=2):
            self.runs.header().moveSection(self.runs.header().visualIndex(column), position)
        for column, width in enumerate((130, 111, 110, 164), 10):
            self.runs.setColumnWidth(column, width)
        self.runs.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        delete = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.runs)
        delete.setContext(Qt.ShortcutContext.WidgetShortcut)
        delete.setAutoRepeat(False)
        delete.activated.connect(lambda: remove_runs(self, self.selected_entries()))
        split = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(split, 1)
        split.addWidget(self.runs)
        bottom = QWidget()
        split.addWidget(bottom)
        details = QVBoxLayout(bottom)
        details.setContentsMargins(0, 6, 0, 0)
        heading, row = self.paired_row(details)
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setFont(font(16, True))
        self.title.setMinimumWidth(100)
        heading.addWidget(self.title, 1)
        self.rerun = button(row, "Run again", lambda: self.configure("again"))
        self.edit = button(row, "Duplicate and edit…", lambda: self.configure("duplicate"))
        self.retry = button(row, "Retry unfinished…", lambda: self.configure("retry"))
        self.pin = button(row, "Set baseline", self.set_baseline)
        self.source = QLabel()
        self.source.setWordWrap(True)
        self.source.setTextFormat(Qt.TextFormat.PlainText)
        self.source.setObjectName("sub")
        details.addWidget(self.source)
        controls, metrics = self.paired_row(details)
        controls.addWidget(QLabel("Baseline"))
        self.baseline = QComboBox()
        self.baseline.setMinimumContentsLength(16)
        self.baseline.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        controls.addWidget(self.baseline, 1)
        self.phase = QComboBox()
        for label, key in (("Full step", "step"), ("Forward", "forward"), ("Backward", "backward")):
            self.phase.addItem(label, key)
        controls.addWidget(self.phase)
        self.measure = QComboBox()
        for k, (label, unit) in METRICS.items():
            self.measure.addItem(f"{label} · {unit}", k)
        metrics.addWidget(self.measure)
        metrics.addWidget(QLabel("Flag increase above"))
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0, 10000)
        self.threshold.setSuffix(" %")
        self.threshold.setValue(5)
        metrics.addWidget(self.threshold)
        self.results = table(
            [
                "Model",
                "Configuration",
                "Checks",
                "Baseline",
                "Median",
                "Min – max",
                "Change",
                "Coverage",
                "Notes",
                "Attempt",
                "TT-MLIR",
                "Training quality",
                "Peak host RSS",
            ]
        )
        self.results.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.results.header().moveSection(9, 1)
        self.results.header().moveSection(10, 2)
        self.results.header().moveSection(11, 5)
        self.results.setColumnWidth(11, 132)
        self.results.headerItem().setToolTip(
            12,
            "Largest resident memory high-water mark across the CPU fixture, worker and reporting processes.",
        )
        self.results.headerItem().setToolTip(
            11,
            "Provisional parameter-gradient assessment across all steps. See Checks for details.",
        )
        self.results.setColumnWidth(9, 80)
        self.results.setColumnWidth(10, 112)
        self.results.setColumnWidth(1, 248)
        self.results.setColumnWidth(5, 193)
        details.addWidget(self.results, 1)
        self.captured = CapturedData()
        details.addWidget(self.captured)
        caption, nav = self.paired_row(details)
        self.trend_title = QLabel()
        self.trend_title.setMinimumWidth(0)
        caption.addWidget(self.trend_title, 1)
        self.grouping = QComboBox()
        self.grouping.addItem("Grouped history", True)
        self.grouping.addItem("Individual captures", False)
        self.grouping.setToolTip(
            "Group matching benchmark revisions and settings. Click a grouped point to select a capture."
        )
        caption.addWidget(self.grouping)
        self.rerun_models = button(nav, "Rerun in suite", self.rerun_selected)
        self.rerun_models.setToolTip(
            "Run the selected models again in this suite using the current code. "
            "Ctrl-click or Shift-click to select several. Previous traces are kept."
        )
        self.open = button(nav, "Open trace", lambda: self.open_trace())
        self.compare = button(nav, "Compare operations", lambda: self.open_trace(True))
        self.export = button(nav, "Export history…", self.save)
        self.trend = Trend()
        self.trend.picked.connect(self.pick_run)
        details.addWidget(self.trend)
        split.setSizes([200, 440])
        self.entries = self.visible = []
        self.selected = None
        self.pinned = host.settings.value("baseline", "") if host.settings is not None else ""
        self.search.textChanged.connect(self.filter)
        self.dirty.toggled.connect(self.filter)
        self.kind.currentIndexChanged.connect(self.filter)
        self.history.currentIndexChanged.connect(self.change_history)
        self.grouping.currentIndexChanged.connect(self.plot)
        self.runs.currentItemChanged.connect(self.select)
        self.runs.itemDoubleClicked.connect(self.open_run)
        self.results.itemDoubleClicked.connect(lambda *_: self.open_trace())
        for tree in (self.runs, self.results):
            tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            tree.customContextMenuRequested.connect(
                lambda pos, table=tree: self.show_menu(table, pos)
            )
        self.results.currentItemChanged.connect(self.plot)
        self.results.itemSelectionChanged.connect(self.update_model_actions)
        self.phase.currentIndexChanged.connect(self.display)
        self.measure.currentIndexChanged.connect(self.display)
        self.baseline.currentIndexChanged.connect(self.display)
        self.threshold.valueChanged.connect(self.display)

    def show_leaderboard(self):
        from .leaderboard import Leaderboard

        dialog = Leaderboard(self)
        dialog.exec()
        dialog.deleteLater()

    def show_campaigns(self):
        from .campaigns import CampaignDialog

        dialog = CampaignDialog(self)
        dialog.exec()
        dialog.deleteLater()
        self.reload(keep_filters=True)

    def show_storage(self):
        from .cleanup import CleanupDialog

        dialog = CleanupDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def paired_row(self, parent, *, minimum=860):
        row = QHBoxLayout()
        left, right = QHBoxLayout(), QHBoxLayout()
        row.addLayout(left, 1)
        row.addLayout(right)
        parent.addLayout(row)
        self.rows.append((row, minimum))
        return left, right

    def resizeEvent(self, event):
        direction = QBoxLayout.Direction
        for row, minimum in self.rows:
            row.setDirection(
                direction.TopToBottom if self.width() < minimum else direction.LeftToRight
            )
        super().resizeEvent(event)
        self.size_source()

    def size_source(self):
        # QSplitter needs an explicit minimum for the wrapping revision label.
        width = self.viewport().width() - self.widget().layout().contentsMargins().left() * 2
        self.source.setMinimumHeight(max(0, self.source.heightForWidth(max(400, width))))

    def selected_entries(self):
        return [self.visible[self.runs.indexOfTopLevelItem(i)] for i in self.runs.selectedItems()]

    def show_menu(self, tree, pos):
        item = tree.itemAt(pos)
        if item is None:
            return
        flags = QItemSelectionModel.SelectionFlag
        selection = flags.NoUpdate if item.isSelected() else flags.ClearAndSelect | flags.Rows
        tree.setCurrentItem(item, 0, selection)
        menu = run_menu(self, self.selected_entries()) if tree is self.runs else model_menu(self)
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(tree.viewport().mapToGlobal(pos))

    def return_from_trace(self, path):
        # Keep the live dashboard (including both tables' scroll positions and
        # any temporary baseline) when returning to the model we opened.
        name = self.current_model()
        if self.selected and name:
            selected = self.selected.models[name][0]
            if selected and selected.resolve() == path and (path / "manifest.json").is_file():
                return
        # A direct launch or a newly captured trace has no dashboard selection.
        if not (path / "manifest.json").is_file():
            self.reload(keep_filters=True)
        elif suite := suite_for_run(path):
            self.reload(suite)
            self.select_models([path.name])
        else:
            self.reload(path)

    def change_history(self):
        self.preference = self.history.currentData()
        if self.host.settings is not None:
            self.host.settings.setValue("runs/history", self.preference)
        self.filter()

    def reload(self, path=None, *, keep_filters=False):
        if keep_filters and not path and self.selected:
            path = self.selected.path
        previous = self.baseline.currentData() if keep_filters else None
        entries = list(catalogue(self.host.output))
        if path and not keep_filters and not any(e.path == path for e in entries):
            entries.insert(0, read_entry(path))
        initial = not self.entries
        self.entries = entries
        counts = Counter(e.scope for e in entries)
        counts[""] = len(entries)
        for i, (scope, label) in enumerate(self.scopes.items()):
            self.history.setItemText(i, f"{label} ({counts[scope]})")
        previous_model = self.model_filter.currentData() if keep_filters else None
        self.model_filter.blockSignals(True)
        self.model_filter.clear()
        self.model_filter.addItem("All models", None)
        for model in sorted(
            {m.get("experiment", name) for e in entries for name, (_, m) in e.models.items()}
        ):
            self.model_filter.addItem(model, model)
        self.model_filter.setCurrentIndex(max(0, self.model_filter.findData(previous_model)))
        self.model_filter.blockSignals(False)
        if initial or not keep_filters or (path and path == self.host.profile.path):
            scope = self.preference
            target = next((e for e in entries if e.path == path), None)
            if target and scope and target.scope != scope:
                scope = target.scope
            self.history.blockSignals(True)
            self.history.setCurrentIndex(max(0, self.history.findData(scope)))
            self.history.blockSignals(False)
        self.baseline.blockSignals(True)
        self.baseline.clear()
        self.baseline.addItem("None", None)
        counts = Counter(e.path.name for e in self.entries)
        for e in self.entries:
            key = e.path.name if counts[e.path.name] == 1 else str(e.path)
            self.baseline.addItem(f"{e.title} · {e.date} · {e.path.parent.parent.name}", key)
        self.baseline.setCurrentIndex(max(0, self.baseline.findData(previous or self.pinned)))
        self.baseline.blockSignals(False)
        if path and not keep_filters:
            self.search.clear()
            self.kind.setCurrentIndex(0)
            self.dirty.setChecked(False)
        self.filter(path=path)

    def filter(self, *_, path=None):
        if path is None and self.selected:
            path = self.selected.path
        model = self.model_filter.currentData()
        performance = self.history.currentData() == "benchmark"
        for index, entry in enumerate(self.entries, 1):
            self.baseline.view().setRowHidden(index, performance and entry.scope != "benchmark")
        self.visible = [
            e
            for e in self.entries
            if not self.history.currentData() or self.history.currentData() == e.scope
            if not model
            or any(m.get("experiment", name) == model for name, (_, m) in e.models.items())
            if e.matches(self.search.text(), self.kind.currentData(), self.dirty.isChecked())
        ]
        self.runs.blockSignals(True)
        self.runs.clear()
        for column in range(10, 14):
            self.runs.setColumnHidden(column, not performance)
        chosen = None
        for e in self.visible:
            models = list(e.models.values())
            count = sum(
                m.get("numeric_pass") is True and m.get("status") == "completed" for _, m in models
            )
            shared = e.revisions
            revisions = [
                shared.get(k, {}).get("commit", "—")[:9] for k in ("workbench", "tt-metal")
            ]
            status = "Dirty" if e.dirty else "Clean" if shared else "Unknown"
            if e.meta.get("mixed_revisions"):
                status = "Mixed · dirty" if e.dirty else "Mixed"
            if e.patch_label:
                status += " · patched"
            item = QTreeWidgetItem(
                self.runs,
                [
                    e.date,
                    e.title,
                    next((m["backend"] for _, m in models if "backend" in m), "—"),
                    e.status,
                    *revisions,
                    f"{count}/{len(models)} passed",
                    status,
                    e.storage,
                    e.label,
                ],
            )
            item.setToolTip(1, str(e.path))
            item.setToolTip(9, f"{e.label} · {e.classification[1]} · {e.path.parent.parent}")
            item.setToolTip(7, e.patch_label)
            item.setForeground(
                3,
                QColor(
                    TEAL
                    if e.status == "Completed"
                    else AMBER
                    if e.status in ("Running", "Mismatch")
                    else ERROR
                ),
            )
            if e.dirty or e.meta.get("mixed_revisions"):
                item.setForeground(7, QColor(AMBER))
            if e.path == path:
                chosen = item
        self.runs.setCurrentItem(chosen or self.runs.topLevelItem(0))
        self.runs.blockSignals(False)
        self.select()

    def select(self):
        i = self.runs.indexOfTopLevelItem(self.runs.currentItem())
        entry = self.visible[i] if i >= 0 else None
        if self.selected and (not entry or entry.path != self.selected.path):
            self.results.clearSelection()
        self.selected = entry
        for control in (self.rerun, self.edit, self.pin, self.export):
            control.setEnabled(bool(entry))
        self.retry.setEnabled(
            bool(
                entry
                and entry.suite
                and not entry.active
                and any(job["status"] != "passed" for job in entry.meta["models"].values())
            )
        )
        self.title.setText(
            entry.title
            if entry
            else "No runs match"
            if self.entries
            else "Start your first profile"
        )
        if entry:
            index = self.baseline.findData(entry.meta.get("baseline") or self.pinned)
            if index > 0:
                self.baseline.setCurrentIndex(index)
            backend = next(
                (m.get("backend") for _, m in entry.models.values() if m.get("backend")), None
            )
            if backend == "cpu" and self.measure.currentData() == "cycles":
                self.measure.setCurrentIndex(self.measure.findData("host_ns"))
            info = [
                f"{k} {v.get('branch') or 'detached'} @ {v['commit'][:9]}{' *' if v.get('dirty') else ''}"
                for k, v in entry.revisions.items()
            ]
            if entry.meta.get("mixed_revisions"):
                info.insert(0, "Mixed revisions · see each model’s attempt for source details")
            if isolation := entry.meta.get("provenance", {}).get("isolation"):
                key = isolation.get("snapshot_id")
                info.insert(0, f"Snapshot {key[:12]}" if key else "Legacy worktree")
            modes = sorted(
                {m["execution"] for _, m in entry.models.values() if m.get("frontend") == "crank"}
            )
            if modes:
                info.insert(0, "TT-Crank · " + ", ".join(modes))
            elif backend == "ttsim":
                stack = (
                    "aligned"
                    if any(m.get("stack") == "aligned" for _, m in entry.models.values())
                    else "reference"
                )
                labels = sorted(
                    {label for _, m in entry.models.values() if (label := xla_mode_label(m))}
                )
                info.insert(0, f"TT-XLA · {stack} · " + ", ".join(labels))
            if entry.patch_label:
                info.insert(0, "Optional patches: " + entry.patch_label)
            status, report = regression_summary(entry)
            if status:
                info.insert(0, status)
            if len(read_stores(self.host.output)) > 1:
                info.insert(0, f"{entry.label} · {entry.path.parent.parent.name}")
            info.append(entry.description)
            info.append(entry.meta.get("error"))
            self.source.setText(
                "   ·   ".join(filter(None, info)) or "Legacy capture · source state unavailable"
            )
            self.source.setToolTip(
                "\n".join(
                    f"{k} {v['commit']} · {v.get('subject', '')}"
                    for k, v in entry.revisions.items()
                )
                + (f"\n{report}" if report else "")
            )
        elif (
            self.history.currentData() == "benchmark"
            and self.entries
            and not any(e.scope == "benchmark" for e in self.entries)
        ):
            self.title.setText("No performance runs yet")
            self.source.setText(
                "Launch a timed benchmark, or select All runs to review and classify earlier captures."
            )
        else:
            self.source.setText("Select New run to profile models, or open a saved run folder.")
        self.size_source()
        self.display()

    def set_baseline(self):
        self.pin_baseline(self.baseline.itemData(self.entries.index(self.selected) + 1))

    def pin_baseline(self, name):
        self.pinned = name
        self.baseline.setCurrentIndex(max(0, self.baseline.findData(self.pinned)))
        if self.host.settings is not None:
            self.host.settings.setValue("baseline", self.pinned)

    def baseline_entry(self):
        i = self.baseline.currentIndex()
        return self.entries[i - 1] if 0 < i <= len(self.entries) else None

    def display(self):
        current = self.current_model()
        selected = self.selected_models()
        self.results.blockSignals(True)
        self.results.clear()
        chosen = None
        base = self.baseline_entry()
        self.baseline.setToolTip(f"Baseline patches: {base.patch_label or 'none'}" if base else "")
        phase, key = self.phase.currentData(), self.measure.currentData()
        models = self.selected.models if self.selected else {}
        reruns = self.selected and any(
            "rerun_id" in job for job in self.selected.meta.get("models", {}).values()
        )
        self.results.setColumnHidden(9, not reruns)
        self.results.setColumnHidden(10, not reruns)
        tt = any(meta.get("backend") == "ttsim" for _, meta in models.values())
        self.results.headerItem().setText(10, "TT-MLIR" if tt else "Workbench")
        for name, (_, meta) in models.items():
            provenance = self.selected.provenance(name)
            repos = provenance.get("repositories", {})
            revision = repos.get("tt-mlir" if tt else "workbench", {})
            before = base.models.get(name, (None, {}))[1] if base else {}
            row = capture_change(self.selected, base, name, phase, key, self.threshold.value())
            stats = metric(meta, phase, key)
            delta = row["change_pct"]
            notes = row["warnings"] if before else ["No match"] if base else []
            if before and base.patch_label != self.selected.patch_label:
                notes.append(
                    f"Patches: {base.patch_label or 'none'} → {self.selected.patch_label or 'none'}"
                )
            if meta.get("fallbacks"):
                notes.append("CPU fallback")
            if archived := meta.get("archive"):
                before = archived.get("before_bytes", 0)
                saved = before - archived.get("after_bytes", before)
                notes.append(
                    f"Archived · {saved / 1024**2:.1f} MiB saved"
                    if archived.get("state") == "complete"
                    else "Archive cleanup pending"
                )
            if meta.get("error"):
                notes.append(meta["error"])
            checks = meta.get("status", "unknown")
            if checks == "completed":
                checks = {True: "Passed", False: "Mismatch"}.get(meta.get("numeric_pass"), "—")
            if meta.get("cancelled"):
                checks = "Cancelled"
            shape = "×".join(map(str, meta.get("input_shape", [meta.get("size", "—")] * 2)))
            mode = "inference" if meta.get("backward") == "none" else meta.get("backward", "")
            quality = meta.get("training_quality")
            title = meta.get("model_title", meta.get("experiment", name))
            if meta.get("variant"):
                title += f" · {meta['variant']}"
            configuration = f"{shape} · {mode} · {meta.get('precision', '')}"
            if meta.get("backend") == "ttsim":
                configuration += f" · O{meta.get('optimizations', {}).get('optimization_level', 0)}"
                configuration += " · " + (
                    "Full"
                    if meta.get("noc")
                    else "Benchmark"
                    if meta.get("device_timing")
                    else "Minimal"
                )
            fidelity = meta.get("optimizations", {}).get("math_fidelity")
            if fidelity:
                configuration += f" · {FIDELITIES.get(fidelity, fidelity)}"
            if executor := xla_mode_label(meta):
                configuration += f" · {executor}"
            item = QTreeWidgetItem(
                self.results,
                [
                    title,
                    configuration,
                    checks,
                    value(row["baseline"]),
                    value(row["candidate"]),
                    f"{value(stats.get('min'))} – {value(stats.get('max'))}",
                    f"{delta:+.2f}%" if delta is not None else "—",
                    f"{stats['covered']}/{stats['steps']} steps" if stats else "—",
                    ", ".join(notes),
                    str(self.selected.attempt(name) or "—"),
                    revision.get("commit", "—")[:9] + ("*" if revision.get("dirty") else ""),
                    quality.capitalize() if quality else "—",
                    f"{meta['peak_host_rss_bytes'] / 1024**2:.1f} MiB"
                    if meta.get("peak_host_rss_bytes")
                    else "—",
                ],
            )
            item.setData(0, Qt.ItemDataRole.UserRole, name)
            item.setToolTip(0, name)
            item.setToolTip(1, configuration)
            item.setToolTip(8, ", ".join(notes))
            item.setToolTip(
                12,
                "\n".join(
                    f"{stage}: {peak / 1024**2:.1f} MiB"
                    for stage, peak in meta.get("host_rss_by_stage", {}).items()
                ),
            )
            details = "\n".join(
                [provenance.get("started_at", "")]
                + [f"{k}: {v['commit']}" for k, v in repos.items()]
                + [
                    f"{key}: {value}"
                    for key, value in (
                        ("Snapshot", provenance.get("isolation", {}).get("snapshot_id")),
                        ("Build", provenance.get("build_id")),
                        ("Image", provenance.get("image")),
                    )
                    if value
                ]
            )
            item.setToolTip(1, configuration + "\n" + details)
            item.setToolTip(9, details)
            item.setToolTip(10, details)
            item.setForeground(2, QColor(TEAL if checks == "Passed" else AMBER))
            if quality:
                color = {"pass": TEAL, "warning": AMBER, "fail": ERROR}.get(quality, SUB)
                item.setForeground(11, QColor(color))
                item.setToolTip(11, self.results.headerItem().toolTip(11))
            if row["regression"] or (delta is not None and delta < 0 and key != "core_pct"):
                item.setForeground(6, QColor(ERROR if row["regression"] else TEAL))
            model = self.model_filter.currentData()
            if (
                model
                and meta.get("experiment", name) == model
                and (not chosen or name == current)
                or not model
                and name == current
            ):
                chosen = item
        self.results.setCurrentItem(chosen or self.results.topLevelItem(0))
        if chosen:
            self.select_models(selected)
        self.results.blockSignals(False)
        self.plot()

    def current_model(self):
        item = self.results.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def selected_models(self):
        return tuple(
            item.data(0, Qt.ItemDataRole.UserRole) for item in self.results.selectedItems()
        )

    def select_models(self, names):
        items = [self.results.topLevelItem(i) for i in range(self.results.topLevelItemCount())]
        selected = [item for item in items if item.data(0, Qt.ItemDataRole.UserRole) in names]
        if selected:
            if self.results.currentItem() not in selected:
                self.results.setCurrentItem(selected[0])
            for item in items:
                item.setSelected(item in selected)

    def update_model_actions(self):
        entry = self.selected
        count = len(self.selected_models())
        self.rerun_models.setVisible(bool(entry and entry.suite))
        self.rerun_models.setText("Rerun in suite" + (f" ({count})" if count > 1 else ""))
        self.rerun_models.setEnabled(
            bool(entry and entry.suite and count and can_change(self, [entry]))
        )

    def rerun_selected(self):
        entry = self.selected
        if not entry or not entry.suite or not can_change(self, [entry]):
            return
        try:
            check_entry(self.host.output, entry)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Cannot rerun models", str(exc))
            return
        names = self.selected_models()
        if names:
            self.host.profile.configure("rerun", SuiteRerun(entry.path.name, names))

    def plot(self):
        self.update_model_actions()
        name = self.current_model()
        base = self.baseline_entry()
        path, meta = self.selected.models[name] if name and self.selected else (None, None)
        self.captured.display(path, meta)
        self.open.setEnabled(bool(path))
        self.compare.setEnabled(
            bool(path and base and base != self.selected and base.models.get(name, (None,))[0])
        )
        mode = ""
        if meta and self.grouping.currentData():
            mode = {"none": "inference · ", "native": "training · "}.get(meta.get("backward"), "")
        self.trend_title.setText(
            f"{self.results.currentItem().text(0)} · {mode}{self.measure.currentText()} · oldest first"
            if name
            else ""
        )
        self.trend.plot(
            self.visible,
            name,
            self.phase.currentData(),
            self.measure.currentData(),
            self.selected,
            self.grouping.currentData(),
            baseline=base,
        )
        if self.history.currentData() == "benchmark":
            self.display_history(name)

    def display_history(self, name):
        """Keep capture rows selectable while showing the chart group's statistics."""
        unit = self.trend.unit
        header = self.runs.headerItem()
        header.setText(10, f"{name or 'Median'} · {unit}")
        header.setToolTip(
            10, f"{self.phase.currentText()} · {self.measure.currentText()} · {name or ''}"
        )
        for index, entry in enumerate(self.visible):
            row = self.runs.topLevelItem(index)
            point = self.trend.by_path.get(entry.path)
            for column in range(10, 14):
                row.setText(column, "—")
                row.setToolTip(
                    column, "Model not in this run" if point is None else ", ".join(point.reasons)
                )
                row.setForeground(column, QColor(SUB))
            if not point or point.reasons:
                continue
            count = len(point.entries)
            row.setText(10, value(point.value) + (f" ×{count}" if count > 1 else ""))
            row.setForeground(10, self.palette().text())
            row.setToolTip(
                10,
                f"{name} · {self.measure.currentText()}\n"
                + "\n".join(e.path.name for e in point.entries),
            )
            row.setText(13, f"{value(min(point.values))} – {value(max(point.values))}")
            for column, reference, label in (
                (11, point.previous_value, (point.previous_revision or "")[:9]),
                (12, point.baseline_value, "Selected baseline"),
            ):
                delta = point.change(reference)
                if delta is None:
                    row.setToolTip(column, "No eligible matching measurement")
                    continue
                row.setText(column, f"{delta:+.2f}%")
                row.setToolTip(column, f"{label}: {value(reference)} {unit}")
                if self.measure.currentData() != "core_pct" and delta:
                    row.setForeground(column, QColor(ERROR if delta > 0 else TEAL))

    def pick_run(self, path):
        # The plot is oldest first and omits runs without the current model.
        for row, entry in enumerate(self.visible):
            if entry.path == path:
                item = self.runs.topLevelItem(row)
                flags = QItemSelectionModel.SelectionFlag
                self.runs.setCurrentItem(item, 0, flags.ClearAndSelect | flags.Rows)
                self.runs.scrollToItem(item)
                return

    def open_run(self):
        if self.selected and not self.selected.suite:
            self.open_trace()
        else:
            self.results.setFocus()

    def open_trace(self, compare=False):
        if not self.open.isEnabled():
            return
        name = self.current_model()
        base = self.baseline_entry() if self.compare.isEnabled() else None
        self.host.select_run(self.selected.models[name][0])
        if compare and self.host.run:
            self.host.compare_operations(base.models[name][0] if base else None)

    def configure(self, mode):
        entry = self.selected
        try:
            if mode == "confirm":
                from profiler.sweeps import confirmation

                values = confirmation(entry.path)
            else:
                values = (
                    suite_profile(entry.path, retry=mode == "retry") if entry.suite else entry.meta
                )
            if mode == "again" and entry.suite:
                self.host.profile.configure(
                    mode, values, purpose=entry.meta.get("provenance", {}).get("purpose")
                )
            else:
                self.host.profile.configure(mode, values)
        except (ImportError, OSError, KeyError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Cannot load settings", str(exc))

    def save(self):
        self.export_entries(self.visible, "history")

    def export_entries(self, entries, name):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export profiling results", f"{name}.zip", "ZIP (*.zip)"
        )
        if path:
            try:
                export_history(
                    entries,
                    path,
                    self.baseline_entry(),
                    self.threshold.value(),
                    grouped=self.grouping.currentData(),
                )
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Export failed", str(exc))
