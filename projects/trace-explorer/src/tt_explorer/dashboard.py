"""Runs, matched comparisons and history. Load full traces only on request."""

from PySide6.QtCore import QItemSelectionModel, QPointF, Qt
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tt_trace.artifacts import load
from tt_trace.benchmarks import METRICS, compare_metric, metric

from .history import catalogue, export_history, read_entry
from .model_picker import TITLES
from .run_menu import model_menu, remove_runs, run_menu
from .style import AMBER, BG, BLUE, ERROR, SUB, TEAL, font


def value(number):
    if number is None:
        return "—"
    return f"{number:,.2f}".rstrip("0").rstrip(".")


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


class Trend(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(104)
        self.setMaximumHeight(155)
        self.points = []

    def plot(self, entries, model, phase, key):
        self.points = []
        for entry in reversed(entries):
            if model in entry.models:
                meta = entry.models[model][1]
                sample = metric(meta, phase, key).get("median")
                self.points.append(
                    (
                        entry,
                        sample,
                        meta.get("numeric_pass") is True
                        and meta.get("status") == "completed"
                        and not meta.get("source_changed"),
                    )
                )
        self.setToolTip(
            "\n".join(
                f"{e.date} · {e.title} · {value(v)} {METRICS[key][1]}" for e, v, _ in self.points
            )
        )
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BG))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QColor(SUB))
        known = [v for _, v, _ in self.points if v is not None]
        if not known:
            p.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter, "No measured samples for this selection"
            )
            return
        lo, hi = min(known), max(known)
        p.drawText(12, 21, value(hi))
        if hi != lo:
            p.drawText(12, self.height() - 27, value(lo))
        left = max(92, p.fontMetrics().horizontalAdvance(value(hi)) + 28)
        last = None
        space = (self.width() - left - 75) / max(len(self.points) - 1, 1)
        for i, (entry, sample, ok) in enumerate(self.points):
            if sample is None:
                last = None
                continue
            fraction = (sample - lo) / (hi - lo) if hi != lo else 0.5
            point = QPointF(left + i * space, 16 + (1 - fraction) * (self.height() - 50))
            p.setPen(QPen(QColor(BLUE), 2))
            if last and ok:
                p.drawLine(last, point)
            p.setPen(QPen(QColor(TEAL if ok else ERROR), 2))
            p.drawEllipse(point, 3, 3)
            if i % max(1, int(115 / max(space, 1)) + 1) == 0:
                p.setPen(QColor(SUB))
                rev = entry.revisions.get("tt-metal", entry.revisions.get("workbench", {}))
                p.drawText(
                    int(point.x()) - 28,
                    self.height() - 9,
                    rev.get("commit", entry.date)[0:8] + ("*" if rev.get("dirty") else ""),
                )
            last = point if ok else None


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
        top = QHBoxLayout()
        layout.addLayout(top)
        title = QLabel("Runs")
        title.setFont(font(21, True))
        top.addWidget(title)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search models, commits, branches, status…")
        self.search.setClearButtonEnabled(True)
        top.addWidget(self.search, 1)
        self.kind = QComboBox()
        for label, key in (("All runs", ""), ("Suites", "suite"), ("Single", "single")):
            self.kind.addItem(label, key)
        top.addWidget(self.kind)
        self.dirty = QCheckBox("Dirty only")
        top.addWidget(self.dirty)
        button(top, "Refresh", lambda: self.reload(keep_filters=True))
        button(top, "New run…", host.profile.primary).setStyleSheet(f"color:{TEAL};font-weight:600")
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
            ]
        )
        self.runs.setAccessibleName("Profiling runs")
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
        row = QHBoxLayout()
        details.addLayout(row)
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setFont(font(16, True))
        self.title.setMinimumWidth(100)
        row.addWidget(self.title, 1)
        self.rerun = button(row, "Run again", lambda: self.configure("again"))
        self.edit = button(row, "Duplicate and edit…", lambda: self.configure("duplicate"))
        self.retry = button(row, "Retry unfinished…", lambda: self.configure("retry"))
        self.pin = button(row, "Set baseline", self.set_baseline)
        self.source = QLabel()
        self.source.setWordWrap(True)
        self.source.setTextFormat(Qt.TextFormat.PlainText)
        self.source.setObjectName("sub")
        details.addWidget(self.source)
        controls = QHBoxLayout()
        details.addLayout(controls)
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
        controls.addWidget(self.measure)
        controls.addWidget(QLabel("Flag increase above"))
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0, 10000)
        self.threshold.setSuffix(" %")
        self.threshold.setValue(5)
        controls.addWidget(self.threshold)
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
            ]
        )
        self.results.setColumnWidth(1, 248)
        self.results.setColumnWidth(5, 193)
        details.addWidget(self.results, 1)
        nav = QHBoxLayout()
        details.addLayout(nav)
        self.trend_title = QLabel()
        nav.addWidget(self.trend_title, 1)
        self.open = button(nav, "Open trace", lambda: self.open_trace())
        self.compare = button(nav, "Compare operations", lambda: self.open_trace(True))
        self.export = button(nav, "Export history…", self.save)
        self.trend = Trend()
        details.addWidget(self.trend)
        split.setSizes([200, 440])
        self.entries = self.visible = []
        self.selected = None
        self.pinned = host.settings.value("baseline", "") if host.settings is not None else ""
        self.search.textChanged.connect(self.filter)
        self.dirty.toggled.connect(self.filter)
        self.kind.currentIndexChanged.connect(self.filter)
        self.runs.currentItemChanged.connect(self.select)
        self.runs.itemDoubleClicked.connect(self.open_run)
        self.results.itemDoubleClicked.connect(lambda *_: self.open_trace())
        for tree in (self.runs, self.results):
            tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            tree.customContextMenuRequested.connect(
                lambda pos, table=tree: self.show_menu(table, pos)
            )
        self.results.currentItemChanged.connect(self.plot)
        self.phase.currentIndexChanged.connect(self.display)
        self.measure.currentIndexChanged.connect(self.display)
        self.baseline.currentIndexChanged.connect(self.display)
        self.threshold.valueChanged.connect(self.display)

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

    def reload(self, path=None, *, keep_filters=False):
        if keep_filters and not path and self.selected:
            path = self.selected.path
        previous = self.baseline.currentData() if keep_filters else None
        self.entries = list(catalogue(self.host.output))
        if path and not keep_filters and not any(e.path == path for e in self.entries):
            self.entries.insert(0, read_entry(path))
        self.baseline.blockSignals(True)
        self.baseline.clear()
        self.baseline.addItem("None", None)
        for e in self.entries:
            self.baseline.addItem(f"{e.title} · {e.date}", e.path.name)
        self.baseline.setCurrentIndex(max(0, self.baseline.findData(previous or self.pinned)))
        self.baseline.blockSignals(False)
        if path and not keep_filters:
            self.search.clear()
            self.kind.setCurrentIndex(0)
            self.dirty.setChecked(False)
        self.filter(path=path)
        self.host.update_run_list()

    def filter(self, *_, path=None):
        self.visible = [
            e
            for e in self.entries
            if e.matches(self.search.text(), self.kind.currentData(), self.dirty.isChecked())
        ]
        self.runs.blockSignals(True)
        self.runs.clear()
        chosen = None
        for e in self.visible:
            prov = e.meta.get("provenance", {})
            models = list(e.models.values())
            count = sum(
                m.get("numeric_pass") is True and m.get("status") == "completed" for _, m in models
            )
            revisions = [
                e.revisions.get(k, {}).get("commit", "—")[:9] for k in ("workbench", "tt-metal")
            ]
            status = "Dirty" if prov.get("dirty") else "Clean" if e.revisions else "Unknown"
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
                ],
            )
            item.setToolTip(1, str(e.path))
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
            if prov.get("dirty"):
                item.setForeground(7, QColor(AMBER))
            if e.path == path:
                chosen = item
        self.runs.setCurrentItem(chosen or self.runs.topLevelItem(0))
        self.runs.blockSignals(False)
        self.select()

    def select(self):
        i = self.runs.indexOfTopLevelItem(self.runs.currentItem())
        self.selected = entry = self.visible[i] if i >= 0 else None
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
            )
        else:
            self.source.setText("Select New run to profile models, or open a saved run folder.")
        self.display()

    def set_baseline(self):
        self.pin_baseline(self.selected.path.name)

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
        self.results.blockSignals(True)
        self.results.clear()
        chosen = None
        base = self.baseline_entry()
        phase, key = self.phase.currentData(), self.measure.currentData()
        for name, (_, meta) in self.selected.models.items() if self.selected else ():
            before = base.models.get(name, (None, {}))[1] if base else {}
            row = compare_metric(before, meta, phase, key, self.threshold.value())
            stats = metric(meta, phase, key)
            delta = row["change_pct"]
            notes = row["warnings"] if before else ["No match"] if base else []
            if meta.get("fallbacks"):
                notes.append("CPU fallback")
            if meta.get("error"):
                notes.append(meta["error"])
            checks = meta.get("status", "unknown")
            if checks == "completed":
                checks = {True: "Passed", False: "Mismatch"}.get(meta.get("numeric_pass"), "—")
            if meta.get("cancelled"):
                checks = "Cancelled"
            shape = "×".join(map(str, meta.get("input_shape", [meta.get("size", "—")] * 2)))
            mode = "inference" if meta.get("backward") == "none" else meta.get("backward", "")
            item = QTreeWidgetItem(
                self.results,
                [
                    TITLES.get(name, name),
                    f"{shape} · {mode} · {meta.get('precision', '')}",
                    checks,
                    value(row["baseline"]),
                    value(row["candidate"]),
                    f"{value(stats.get('min'))} – {value(stats.get('max'))}",
                    f"{delta:+.2f}%" if delta is not None else "—",
                    f"{stats['covered']}/{stats['steps']} steps" if stats else "—",
                    ", ".join(notes),
                ],
            )
            item.setData(0, Qt.ItemDataRole.UserRole, name)
            item.setToolTip(8, ", ".join(notes))
            item.setForeground(2, QColor(TEAL if checks == "Passed" else AMBER))
            if row["regression"] or (delta is not None and delta < 0 and key != "core_pct"):
                item.setForeground(6, QColor(ERROR if row["regression"] else TEAL))
            if name == current:
                chosen = item
        self.results.setCurrentItem(chosen or self.results.topLevelItem(0))
        self.results.blockSignals(False)
        self.plot()

    def current_model(self):
        item = self.results.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def plot(self):
        name = self.current_model()
        base = self.baseline_entry()
        path = self.selected.models[name][0] if name and self.selected else None
        self.open.setEnabled(bool(path))
        self.compare.setEnabled(
            bool(path and base and base != self.selected and base.models.get(name, (None,))[0])
        )
        self.trend_title.setText(
            f"{TITLES.get(name, name)} · {self.measure.currentText()} · oldest first"
            if name
            else ""
        )
        self.trend.plot(self.visible, name, self.phase.currentData(), self.measure.currentData())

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
        self.host.refresh(self.selected.models[name][0])
        if compare and self.host.run:
            self.host.profile.compare(base.models[name][0] if base else None)

    def configure(self, mode):
        entry = self.selected
        try:
            values = load(entry.path / "configuration.json") if entry.suite else entry.meta
            if entry.suite:
                for key in ("name", "description"):
                    if key in entry.meta:
                        values[key] = entry.meta[key]
            if mode == "retry":
                jobs = entry.meta["models"]
                values["profiles"] = [
                    p for p in values["profiles"] if jobs[p["experiment"]]["status"] != "passed"
                ]
                values["retry_of"] = entry.path.name
            self.host.profile.configure(mode, values)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Cannot load settings", str(exc))

    def save(self):
        self.export_entries(self.visible, "history")

    def export_entries(self, entries, name):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export profiling results", f"{name}.zip", "ZIP (*.zip)"
        )
        if path:
            try:
                export_history(entries, path, self.baseline_entry(), self.threshold.value())
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Export failed", str(exc))
