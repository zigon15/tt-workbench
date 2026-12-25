"""PySide6 workspace for stepping through a recorded run."""

import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QShortcut, QTextCursor, QTextFormat
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tt_topology import Link
from tt_trace.artifacts import load

from .chip import ChipMap, link_name, rate_text
from .data import Document, Run, kernel_document, kernels, run_choices, short_op, size_text
from .graph import Diagram, dependency_graph
from .style import BG, ERROR, NETWORKS, SELECTED, SHARED, STYLE, SUB, TEXT, font, icon, palette
from .widgets import EventDelegate, Inspector, Timeline, browser


def box(vertical=False, margin=0, spacing=0):
    widget = QWidget()
    layout = QVBoxLayout(widget) if vertical else QHBoxLayout(widget)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(spacing)
    return widget, layout


def label(text, name="sub"):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setObjectName(name)
    return w


def button(symbol, hint, callback):
    w = QToolButton()
    w.setIcon(icon(symbol, BG if symbol == "play" else SUB))
    w.setIconSize(QSize(18, 18))
    w.setFixedSize(30, 30)
    w.setObjectName(symbol)
    w.setToolTip(hint)
    w.setAccessibleName(hint)
    w.setCursor(Qt.CursorShape.PointingHandCursor)
    w.clicked.connect(callback)
    return w


class Selector(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(SUB), 1.5))
        x, y = self.width() - 14, self.height() // 2
        p.drawLine(x - 4, y - 2, x, y + 2)
        p.drawLine(x, y + 2, x + 4, y - 2)


def combo(hint, width=None):
    w = Selector()
    w.setAccessibleName(hint)
    w.setToolTip(hint)
    w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    if width:
        w.setFixedWidth(width)
    return w


def split(orientation, items, sizes, stretch):
    group = QSplitter(orientation)
    group.setHandleWidth(1)
    group.setChildrenCollapsible(False)
    for i, item in enumerate(items):
        group.addWidget(item)
        group.setStretchFactor(i, int(i == stretch))
    group.setSizes(sizes)
    return group


class Viewer(QMainWindow):
    def __init__(
        self,
        output,
        path=None,
        step=None,
        phase=None,
        module=None,
        view=None,
        clock=None,
        link=None,
    ):
        super().__init__()
        self.setWindowTitle("Trace Explorer")
        self.setWindowIcon(icon("logo"))
        self.setFont(font())
        self.setPalette(palette())
        self.setStyleSheet(STYLE)
        self.output = Path(output)
        self.clock = clock
        self.run = None
        self.indices = []
        self.docs = []
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.move_by(1))
        base, root = box(True, spacing=1)
        base.setObjectName("base")
        self.setCentralWidget(base)
        root.addWidget(self.header())
        root.addWidget(self.transport())
        self.inspector = Inspector()
        self.core_info = browser()
        self.core_info.anchorClicked.connect(self.inspect_traffic)
        self.inspector.inspect.connect(lambda doc: self.show_docs([doc]))
        body = split(
            Qt.Orientation.Horizontal,
            [self.operations(), self.workspace(), self.inspector],
            [282, 730, 341],
            1,
        )
        root.addWidget(split(Qt.Orientation.Vertical, [body, self.history()], [696, 164], 0), 1)
        self.status = label("", "status")
        root.addWidget(self.status)
        self.setMinimumSize(975, 645)
        size = QApplication.primaryScreen().availableGeometry().size()
        self.resize(min(1510, int(size.width() * 0.94)), min(980, int(size.height() * 0.93)))
        for key, fn in [
            ("Left", lambda: self.move_by(-1)),
            ("Right", lambda: self.move_by(1)),
            ("Space", self.toggle),
            ("Ctrl+F", self.search.setFocus),
            ("Ctrl+O", self.open_folder),
            (
                "Escape",
                lambda: (
                    self.pick_core(None) if self.tabs.currentWidget() == self.chip_page else None
                ),
            ),
            ("Home", lambda: self.seek(0)),
            ("End", lambda: self.seek(len(self.indices) - 1)),
        ]:
            QShortcut(QKeySequence(key), self, activated=fn)
        self.refresh(path, step, phase, module)
        if link is not None:
            if view and view != "chip":
                raise ValueError("--link requires the chip view")
            if not self.indices or not self.run.traffic:
                raise ValueError("No NoC traffic recorded for this selection")
            view = "chip"
            self.pick_link(link)
            if not self.chip_map.history:
                raise ValueError(
                    f"No recorded payload routes use {link_name(link)} in this selection"
                )
            if not self.commands:
                self.seek(self.chip_map.history[0][0])
        if view:
            if view == "chip" and (not self.run or not self.run.chip):
                raise ValueError("Chip view requires a TT-Sim run and a Blackhole descriptor")
            self.tabs.setCurrentWidget(
                {
                    "path": self.pipeline,
                    "graph": self.tabs.widget(1),
                    "chip": self.chip_page,
                    "checks": self.check_page,
                    "source": self.code_page,
                }[view]
            )

    def header(self):
        w, row = box(margin=10, spacing=9)
        logo = QLabel()
        logo.setPixmap(icon("logo").pixmap(29, 29))
        row.addWidget(logo)
        row.addWidget(label("Trace Explorer", "brand"))
        row.addSpacing(16)
        self.runs = combo("Select a saved run")
        self.runs.setMaximumWidth(520)
        self.runs.currentIndexChanged.connect(lambda: self.select_run(self.runs.currentData()))
        row.addWidget(self.runs, 1)
        row.addWidget(button("folder", "Open run folder  Ctrl+O", self.open_folder))
        row.addWidget(
            button("refresh", "Reload runs", lambda: self.refresh(self.runs.currentData()))
        )
        row.addStretch()
        self.badge = label("Offline", "tag")
        row.addWidget(self.badge)
        self.check_button = QPushButton("Checks")
        self.check_button.clicked.connect(lambda: self.tabs.setCurrentWidget(self.check_page))
        row.addWidget(self.check_button)
        return w

    def transport(self):
        w, row = box(margin=8, spacing=6)
        self.prev = button("prev", "Previous operation  ←", lambda: self.move_by(-1))
        self.play = button("play", "Play or pause  Space", self.toggle)
        self.next = button("next", "Next operation  →", lambda: self.move_by(1))
        for tool in (self.prev, self.play, self.next):
            row.addWidget(tool)
        self.position = label("0 / 0")
        self.position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.position.setMinimumWidth(76)
        row.addWidget(self.position)
        self.speed = combo("Playback speed", 81)
        for factor in (0.5, 1, 2, 4):
            self.speed.addItem(f"{factor}×", int(900 / factor))
        self.speed.setCurrentIndex(1)
        self.speed.currentIndexChanged.connect(
            lambda: self.timer.setInterval(self.speed.currentData())
        )
        row.addWidget(self.speed)
        row.addSpacing(18)
        self.step = combo("Training step", 110)
        self.phase = combo("Training pass", 138)
        self.phase.addItem("Both passes", None)
        self.phase.addItem("Forward", "forward")
        self.phase.addItem("Backward", "backward")
        self.layer = combo("Module or attribution", 157)
        for field in (self.step, self.phase, self.layer):
            field.currentIndexChanged.connect(self.filter_events)
            row.addWidget(field)
        row.addStretch()
        self.search = QLineEdit()
        self.search.setMinimumWidth(142)
        self.search.setMaximumWidth(305)
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setPlaceholderText("Find op, kernel or ID    Ctrl+F")
        self.search.textChanged.connect(self.filter_events)
        row.addWidget(self.search, 1)
        return w

    def operations(self):
        w, col = box(True)
        w.setMinimumWidth(196)
        head, row = box(margin=12)
        row.addWidget(label("Operations", "heading"))
        row.addStretch()
        self.total = label("")
        row.addWidget(self.total)
        col.addWidget(head)
        self.ops = QListWidget()
        self.ops.setItemDelegate(EventDelegate(self.ops))
        self.ops.setMouseTracking(True)
        self.ops.setUniformItemSizes(True)
        self.ops.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.ops.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.ops.currentRowChanged.connect(self.on_select)
        col.addWidget(self.ops)
        return w

    def workspace(self):
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(355)
        self.pipeline = Diagram()
        self.pipeline.inspect.connect(self.inspect_stage)
        self.tabs.addTab(self.pipeline, "Op path")
        graph_page, layout = box(True)
        bar, row = box(margin=8, spacing=5)
        self.files = combo("Recorded graph or MLIR file")
        self.files.currentIndexChanged.connect(self.draw_graph)
        row.addWidget(self.files, 1)
        self.graph = Diagram()
        self.graph.jump.connect(self.jump)
        row.addWidget(button("minus", "Zoom out", lambda: self.graph.zoom(0.8)))
        row.addWidget(button("fit", "Fit graph", lambda: self.graph.fit(full=True)))
        row.addWidget(button("plus", "Zoom in", lambda: self.graph.zoom(1.25)))
        layout.addWidget(bar)
        layout.addWidget(self.graph)
        self.tabs.addTab(graph_page, "Data flow")
        self.chip_page, layout = box(True)
        bar, row = box(margin=8, spacing=6)
        self.map_mode = combo("Model directed router hops, isolate shared links or see endpoints")
        self.map_mode.addItem("Link load", "links")
        self.map_mode.addItem("Shared links", "shared")
        self.map_mode.addItem("Endpoints", "endpoints")
        row.addWidget(self.map_mode, 1)
        self.network = combo("NoC fabric")
        self.network.addItem("Both NoCs", None)
        self.network.addItem("NoC 0", 0)
        self.network.addItem("NoC 1", 1)
        self.direction = combo("Transfer direction")
        self.direction.addItems(["Reads + writes", "Reads", "Writes"])
        for item in (self.map_mode, self.network, self.direction):
            item.currentIndexChanged.connect(self.change_map)
        row.addWidget(self.network, 1)
        row.addWidget(self.direction, 1)
        self.clear_core = QPushButton("Reset")
        self.clear_core.setToolTip("Clear pinned link or tile")
        self.clear_core.clicked.connect(lambda: self.pick_core(None))
        row.addWidget(self.clear_core)
        self.source_only = QPushButton("Source only")
        self.source_only.setCheckable(True)
        self.source_only.setToolTip("Select a tile to isolate the payloads it sends")
        self.source_only.toggled.connect(self.filter_traffic)
        row.addWidget(self.source_only)
        layout.addWidget(bar)
        self.chip_title = label("", "heading")
        self.chip_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.chip_title)
        self.chip_map = ChipMap()
        self.chip_map.picked.connect(self.pick_core)
        self.chip_map.link_picked.connect(self.pick_link)
        self.animate = QTimer(self)
        self.animate.timeout.connect(self.animate_traffic)
        layout.addWidget(self.chip_map, 1)
        self.flow = label("")
        self.flow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.flow.setWordWrap(True)
        layout.addWidget(self.flow)
        bar, row = box(margin=8, spacing=7)
        self.tx_prev = button(
            "prev", "Previous transfer", lambda: self.transfer.setValue(self.transfer.value() - 1)
        )
        self.tx_next = button(
            "next", "Next transfer", lambda: self.transfer.setValue(self.transfer.value() + 1)
        )
        self.transfer = QSlider(Qt.Orientation.Horizontal)
        self.transfer.setToolTip(
            "Individual transfer by recorded tick. Far left shows the whole operation."
        )
        self.transfer.valueChanged.connect(self.show_transfer)
        self.tx_position = label("All")
        self.tx_all = QPushButton("Show all")
        self.tx_all.clicked.connect(lambda: self.transfer.setValue(0))
        for item in (self.tx_prev, self.tx_next, self.transfer, self.tx_position, self.tx_all):
            row.addWidget(item)
        layout.addWidget(bar)
        self.tabs.addTab(self.chip_page, "Chip / NoC")
        self.code_page, layout = box(True)
        bar, row = box(margin=8)
        self.doc_choice = combo("Source or IR site")
        self.doc_choice.currentIndexChanged.connect(self.show_code)
        row.addWidget(self.doc_choice)
        self.doc_prev = button("prev", "Previous source or kernel", lambda: self.change_doc(-1))
        self.doc_next = button("next", "Next source or kernel", lambda: self.change_doc(1))
        row.addWidget(self.doc_prev)
        row.addWidget(self.doc_next)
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
        self.tabs.addTab(self.code_page, "Source")
        self.check_page, layout = box(True, margin=12, spacing=10)
        self.check_title = label("", "heading")
        self.check_title.setWordWrap(True)
        layout.addWidget(self.check_title)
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
        self.tabs.addTab(self.check_page, "Checks")
        self.tabs.currentChanged.connect(self.on_tab)
        return self.tabs

    def history(self):
        w, col = box(True)
        w.setMinimumHeight(145)
        top, row = box(margin=9, spacing=12)
        self.plot_name = label("Memory", "heading")
        row.addWidget(self.plot_name)
        self.series = combo("Memory series", 215)
        self.series.currentIndexChanged.connect(self.set_series)
        row.addWidget(self.series)
        self.memory_value = label("")
        row.addWidget(self.memory_value)
        row.addStretch()
        row.addWidget(label("EXECUTION ORDER", "caption"))
        self.timeline = Timeline()
        self.timeline.scrub.connect(self.seek)
        col.addWidget(top)
        col.addWidget(self.timeline, 1)
        return w

    def open_folder(self):
        self.stop()
        folder = QFileDialog.getExistingDirectory(
            self, "Open run containing manifest.json", str(self.output)
        )
        if folder:
            try:
                self.refresh(Path(folder))
            except (OSError, KeyError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot open run", str(exc))

    def refresh(self, path=None, step=None, phase=None, module=None):
        self.stop()
        choices = dict(run_choices(self.output))
        if path:
            path = Path(path).resolve()
            if path not in choices:
                choices[path] = load(path / "manifest.json")
        with QSignalBlocker(self.runs):
            self.runs.clear()
            for folder, meta in choices.items():
                self.runs.addItem(
                    f"{meta['experiment']}   /   {folder.name}   ·   {meta['status']}", folder
                )
            if path:
                self.runs.setCurrentIndex(list(choices).index(path))
        self.select_run(self.runs.currentData(), step, phase, module)

    def select_run(self, path, step=None, phase=None, module=None):
        self.stop()
        self.run = None
        if path:
            try:
                self.run = Run(path)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.empty(f"Cannot load run: {exc}")
                return
        if self.run is None:
            self.empty("No runs found. Open a run folder or capture a run with tt-profile run.")
            return
        r = self.run
        meta = r.meta
        self.setWindowTitle(f"{meta['experiment']}  ·  {r.path.name}  —  Trace Explorer")
        dtype = {"float32": "FP32", "bfloat16": "BF16"}.get(meta.get("precision"), "")
        self.badge.setText(f"{'CPU' if r.cpu else 'TT-Sim'}   ·   {dtype}")
        self.status.setText(f" {r.path.name}    /    {meta.get('backward', 'native')} backward")
        with (
            QSignalBlocker(self.step),
            QSignalBlocker(self.phase),
            QSignalBlocker(self.layer),
            QSignalBlocker(self.search),
            QSignalBlocker(self.files),
            QSignalBlocker(self.series),
        ):
            self.search.clear()
            self.step.clear()
            self.step.addItem("All steps", None)
            for n in range(meta["steps"]):
                self.step.addItem(f"Step {n}", n)
            self.layer.clear()
            self.layer.addItem("All layers", None)
            for name in r.layers:
                self.layer.addItem(name, name)
            if not r.cpu:
                self.layer.addItem("Generated", "compiler_generated")
                self.layer.addItem("Unresolved", "unresolved")
            for field, value in ((self.step, step), (self.phase, phase), (self.layer, module)):
                field.setCurrentIndex(0 if value is None else field.findData(value))
                if field.currentIndex() < 0:
                    raise ValueError(f"No {field.toolTip().lower()} {value!r} in {r.path.name}")
            self.series.clear()
            for name in r.pools:
                self.series.addItem(f"{name}  ·  live", name)
            self.series.addItem("Logical tensor bytes", "logical")
            if not r.cpu:
                self.series.addItem("Padded tensor bytes", "padded")
            self.files.clear()
            names = {
                "fx": "PyTorch FX",
                "forward": "AOT · Forward",
                "backward": "AOT · Backward",
                "tt_forward": "TT-XLA · Forward",
                "tt_backward": "TT-XLA · Backward",
            }
            for file in sorted(
                (r.path / "graphs").glob("*.json"), key=lambda f: (f.stem != "fx", f.name)
            ):
                self.files.addItem(names.get(file.stem, file.stem), f"graphs/{file.name}")
            for file in sorted({op["file"] for op in r.ir}):
                self.files.addItem(Path(file).name, file)
        self.show_checks()
        self.vertices = {}
        self.tabs.setTabEnabled(self.tabs.indexOf(self.chip_page), bool(r.chip))
        self.chip_map.chip = r.chip
        self.chip_map.clock = self.clock or r.clock
        self.chip_map.selected = None
        self.chip_map.selected_link = None
        self.timeline.link_history = {}
        self.chip_map.hover = None
        self.chip_map.group = None
        self.chip_map.set_transfers([])
        with (
            QSignalBlocker(self.network),
            QSignalBlocker(self.direction),
            QSignalBlocker(self.source_only),
        ):
            self.source_only.setChecked(False)
            self.network.setCurrentIndex(0)
            self.direction.setCurrentIndex(0)
        self.tabs.setCurrentWidget(self.pipeline if r.events else self.check_page)
        self.filter_events(initial=True)
        if r.traffic and r.events:
            self.series.addItem("Both NoCs · payload rate", "noc")
            self.series.addItem("NoC 0 · payload rate", "noc0")
            self.series.addItem("NoC 1 · payload rate", "noc1")
            self.series.setCurrentIndex(self.series.findData("noc"))
            self.tabs.setCurrentWidget(self.chip_page)

    def show_checks(self):
        rows = self.run.checks
        good = sum(bool(r["pass"]) for r in rows)
        failed = self.run.meta["status"] == "failed"
        text = f"{good}/{len(rows)} checks passed" if rows else "No checks"
        self.check_button.setText("Run failed" if failed else text)
        self.check_button.setObjectName("failed" if failed or good < len(rows) else "check")
        self.check_button.style().polish(self.check_button)
        self.check_title.setText(self.run.meta.get("error") or f"CPU reference   /   {text}")
        self.checks.setRowCount(len(rows))
        for row, check in enumerate(rows):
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
        self.output_log.setPlainText(Document("Worker", "logs/worker.log").read(self.run.path))
        self.output_log.moveCursor(QTextCursor.MoveOperation.End)

    def empty(self, text):
        self.status.setText(text)
        self.badge.setText("Offline")
        self.checks.setRowCount(0)
        self.check_title.setText(text)
        self.check_button.setText("No checks")
        self.check_button.setObjectName("check")
        self.check_button.style().polish(self.check_button)
        self.output_log.clear()
        self.tabs.setCurrentIndex(0)
        self.chip_map.chip = None
        self.filter_events()
        self.pipeline.clear("Open a saved run folder to begin")

    def filter_events(self, *_, initial=False):
        self.stop()
        r = self.run
        self.indices = (
            r.matching(
                self.step.currentData(),
                self.phase.currentData(),
                self.layer.currentData(),
                self.search.text().strip(),
            )
            if r
            else []
        )
        self.total.setText(f"{len(self.indices)} / {len(r.events)}" if r else "0")
        with QSignalBlocker(self.ops):
            self.ops.clear()
            for i in self.indices:
                e = r.events[i]
                item = QListWidgetItem()
                roles = {a.get("role") for a in r.links[e["id"]]}
                suffix = (
                    " · dX"
                    if "input_gradient" in roles
                    else " · dW"
                    if "weight_gradient" in roles
                    else ""
                )
                item.setData(Qt.ItemDataRole.UserRole, (i, e, ", ".join(r.modules[i]) + suffix))
                item.setToolTip(f"{e['operation']}   ·   {e['id']}")
                self.ops.addItem(item)
        self.set_series()
        if not self.indices:
            self.on_select(-1)
            return
        # Start a TT capture at the first attributed compute op. Home always
        # reaches the setup/format conversions that appeared before it.
        pos = 0
        if initial and not r.cpu:
            pos = next(
                (
                    j
                    for j, i in enumerate(self.indices)
                    if r.modules[i] and r.events[i]["operation"].startswith(("Matmul", "Conv"))
                ),
                0,
            )
        self.seek(pos)

    def set_series(self):
        self.plot_name.setText(
            "NoC rate" if str(self.series.currentData()).startswith("noc") else "Memory"
        )
        self.timeline.configure(self.run, self.indices, self.series.currentData())
        self.memory_label()

    def memory_label(self):
        pos = self.timeline.current
        if not 0 <= pos < len(self.indices):
            self.memory_value.clear()
            return
        pool = self.run.pools.get(self.series.currentData())
        if self.timeline.is_rate:
            current = rate_text(self.timeline.values[pos], self.chip_map.clock)
            self.memory_value.setText(f"{current}    /    Dispatch average")
            return
        current = size_text(self.timeline.values[pos])
        legend = (
            f"Tracked peak  {size_text(pool.peak)}" if pool else "Estimated I/O · includes views"
        )
        self.memory_value.setText(f"{current}    /    {legend}")

    def on_select(self, row):
        count = len(self.indices)
        self.position.setText(f"{row + 1}  /  {count}")
        self.prev.setEnabled(row > 0)
        self.next.setEnabled(0 <= row < count - 1)
        self.play.setEnabled(count > 1)
        self.timeline.current = row
        self.timeline.update()
        self.memory_label()
        if row < 0:
            self.inspector.display(None, None)
            self.pipeline.clear("No matching operations")
            self.graph.clear()
            self.docs = []
            self.doc_choice.clear()
            self.code.clear()
            self.filename.clear()
            self.chip_map.group = None
            self.filter_traffic()
            return
        i = self.indices[row]
        e = self.run.events[i]
        stages = self.run.stages(i)
        self.pipeline.path(stages, e)
        previous = self.doc_choice.currentIndex()
        old_doc = self.docs[previous] if 0 <= previous < len(self.docs) else None
        self.docs = [doc for stage in stages for doc in stage.documents]
        self.docs.extend(kernel_document(kind, k) for kind, k in kernels(e))
        self.inspector.display(self.run, i)
        self.chip_map.group = self.run.traffic.get((e.get("device"), e.get("dispatch_id")))
        self.filter_traffic()
        self.status.setText(
            f" {self.run.meta['experiment']}   /   {self.run.meta.get('backward', 'native')} backward"
            f"     ·     {e['id']}     ·     {e.get('reason') or e['attribution'].replace('_', ' ')}"
        )
        if self.tabs.currentWidget() == self.code_page and old_doc:
            # Follow the same compiler stage or kernel category across dispatches.
            def related(doc):
                if old_doc.kernel:
                    return (
                        doc.kernel
                        and doc.title.partition(" / ")[0] == old_doc.title.partition(" / ")[0]
                    )
                return doc.path == old_doc.path

            self.populate_docs(next((j for j, d in enumerate(self.docs) if related(d)), 0))
        else:
            self.on_tab()
        if row == count - 1:
            self.stop()

    def on_tab(self, *_):
        if self.tabs.currentWidget() == self.chip_page:
            if self.inspector.indexOf(self.core_info) < 0:
                self.inspector.insertTab(0, self.core_info, "Chip")
            self.inspector.setCurrentWidget(self.core_info)
            self.animate.start(55)
        elif self.inspector.indexOf(self.core_info) >= 0:
            self.animate.stop()
            self.inspector.removeTab(self.inspector.indexOf(self.core_info))
        if self.tabs.currentIndex() == 1:
            self.draw_graph()
        elif self.tabs.currentWidget() == self.code_page:
            self.populate_docs()

    def animate_traffic(self):
        if self.chip_map.transfers and self.isVisible():
            self.chip_map.progress = (self.chip_map.progress + 0.033) % 1
            self.chip_map.update()

    def pick_core(self, point, source=False):
        self.stop()
        self.unpin()
        self.chip_map.selected = point
        with QSignalBlocker(self.source_only):
            self.source_only.setChecked(source)
        self.filter_traffic()
        self.inspector.setCurrentWidget(self.core_info)

    def inspect_traffic(self, url):
        action = url.scheme()
        if action == "clear":
            self.pick_link(None)
        elif action == "link":
            noc, x, y, dx, dy = map(int, url.path().split(","))
            self.pick_link(Link(noc, (x, y), (dx, dy)))
        elif action == "tx":
            self.transfer.setValue(int(url.path()))
        elif action == "op":
            self.stop()
            self.seek(int(url.path()))
        else:
            self.pick_core(tuple(map(int, url.path().split(","))), source=True)

    def change_map(self):
        self.unpin()
        self.chip_map.mode = self.map_mode.currentData()
        self.filter_traffic()

    def unpin(self):
        self.chip_map.selected_link = None
        self.timeline.link_history = {}
        pos = self.series.findData("noc-link")
        if pos >= 0:
            if pos == self.series.currentIndex():
                self.series.setCurrentIndex(self.series.findData("noc"))
            self.series.removeItem(pos)

    def pick_link(self, link):
        self.stop()
        self.unpin()
        if link is not None and self.indices:
            self.chip_map.selected = None
            self.chip_map.selected_link = link
            with QSignalBlocker(self.source_only):
                self.source_only.setChecked(False)
            device = self.run.events[self.indices[self.ops.currentRow()]]["device"]
            read = [None, True, False][self.direction.currentIndex()]
            self.timeline.link_history = self.run.link_history(device, link, read)
            self.series.addItem(link_name(link), "noc-link")
            self.series.setCurrentIndex(self.series.count() - 1)
        self.filter_traffic()
        self.inspector.setCurrentWidget(self.core_info)

    def filter_traffic(self, *_):
        chip = self.chip_map
        chip.network = self.network.currentData()
        self.clear_core.setEnabled(chip.selected is not None or chip.selected_link is not None)
        self.source_only.setEnabled(chip.selected is not None)
        self.commands = []
        if chip.group:
            for t in chip.group.transfers:
                if chip.network is not None and t.noc != chip.network:
                    continue
                if self.direction.currentIndex() not in (0, 1 if t.read else 2):
                    continue
                if chip.selected and chip.selected != t.issuer and chip.selected not in t.peers:
                    continue
                if self.source_only.isChecked() and t.source != chip.selected:
                    continue
                self.commands.append(t)
        self.commands = chip.load_commands(self.commands)
        chip.history = []
        if chip.selected_link:
            for pos, i in enumerate(self.indices):
                volume = self.timeline.link_history.get(i)
                if volume:
                    event = self.run.events[i]
                    layer = "+".join(self.run.modules[i]) or short_op(event["operation"])
                    title = f"#{event['dispatch_id']} · {layer} · {event['step']} {event['phase']}"
                    chip.history.append((pos, title, volume))
            chip.history.sort(key=lambda item: -item[2])
        with QSignalBlocker(self.transfer):
            self.transfer.setRange(0, len(self.commands))
            self.transfer.setValue(0)
        self.show_transfer(0)

    def show_transfer(self, pos):
        chip = self.chip_map
        count = len(self.commands)
        self.tx_position.setText(f"{pos or 'All'} / {count}")
        self.tx_prev.setEnabled(pos > 0)
        self.tx_next.setEnabled(pos < count)
        self.transfer.setEnabled(count > 0)
        self.tx_all.setEnabled(pos > 0)
        chip.set_transfers(self.commands[pos - 1 : pos] if pos else self.commands)
        self.core_info.setHtml(chip.description())
        if not chip.chip or not self.indices or self.ops.currentRow() < 0:
            self.chip_title.clear()
            self.flow.clear()
            return
        i = self.indices[self.ops.currentRow()]
        event = self.run.events[i]
        self.chip_title.setText(
            f"{chip.chip.arch}    /    {short_op(event['operation'])}    ·    #{event.get('dispatch_id', '—')}"
        )
        self.flow.setTextFormat(Qt.TextFormat.RichText)
        if chip.group:
            reads = sum(t.size for t in chip.transfers if t.read)
            writes = sum(t.size for t in chip.transfers if not t.read)
            nets = chip.group.summary(chip.transfers)["networks"]
            rates = [rate_text(net["bytes_per_tick"], chip.clock) for net in nets]
            if chip.selected_link:
                mode = f"Pinned {link_name(chip.selected_link)}"
            elif chip.mode != "endpoints":
                shared = sum(use.shared for use in chip.loads.values())
                mode = f"<span style='color:{SHARED}'>{shared} shared</span> / {len(chip.loads)} modeled links"
            else:
                mode = "Core I/O in KiB · hover for paths" if chip.dense else "Source → destination"
            detail = (
                f"{len(chip.group.cores)} recorded cores   ·   {size_text(reads)} read   ·   "
                f"{size_text(writes)} written   ·   {mode}<br>"
                f"<span style='color:{NETWORKS[0]}'>● NoC 0 &nbsp; {rates[0]}</span>  &nbsp; "
                f"<span style='color:{NETWORKS[1]}'>● NoC 1 &nbsp; {rates[1]}</span>"
            )
        else:
            source = "Saved" if chip.chip.captured else "Local reference"
            detail = f"{source} topology only · No matched traffic for this operation.<br>Capture with --noc to record transfers."
        self.flow.setText(detail)

    def draw_graph(self, *_):
        if not self.indices or not self.files.currentData() or self.ops.currentRow() < 0:
            return
        e = self.run.events[self.indices[self.ops.currentRow()]]
        selected = {
            a[k]
            for a in self.run.links[e["id"]]
            for k in ("fx_id", "node_id", "forward")
            if a.get(k)
        }
        selected.update(n.removeprefix("tt_") for n in list(selected))
        filename = self.files.currentData()
        if filename not in self.vertices:
            self.vertices[filename] = dependency_graph(self.run, filename)
        self.graph.dependencies(self.vertices[filename], selected)

    def jump(self, vertex):
        self.stop()
        candidates = []
        for pos, i in enumerate(self.indices):
            links = self.run.links[self.run.events[i]["id"]]
            if any(
                key in vertex.markers
                for a in links
                for key in (
                    a["node_id"],
                    a["node_id"].removeprefix("tt_"),
                    a["fx_id"],
                    a["forward"],
                )
            ):
                candidates.append(pos)
        if candidates:
            self.seek(min(candidates, key=lambda j: abs(j - self.ops.currentRow())))
        self.inspect_stage(vertex.stage)

    def inspect_stage(self, stage):
        if stage.documents:
            self.show_docs(stage.documents)
        else:
            self.inspector.setCurrentIndex(3)

    def show_docs(self, docs):
        self.stop()
        if not docs:
            return
        if docs[0] not in self.docs:
            self.docs.extend(docs)
        self.tabs.setCurrentWidget(self.code_page)
        self.populate_docs(self.docs.index(docs[0]))

    def populate_docs(self, pos=0):
        with QSignalBlocker(self.doc_choice):
            self.doc_choice.clear()
            for doc in self.docs:
                self.doc_choice.addItem(doc.title)
            self.doc_choice.setCurrentIndex(pos)
        self.show_code(pos)

    def change_doc(self, delta):
        self.doc_choice.setCurrentIndex(self.doc_choice.currentIndex() + delta)

    def show_code(self, pos):
        self.doc_prev.setEnabled(pos > 0)
        self.doc_next.setEnabled(0 <= pos < len(self.docs) - 1)
        if not 0 <= pos < len(self.docs):
            return
        doc = self.docs[pos]
        prefix = "Local TT-Metal checkout · version may differ  /  " if doc.kernel else ""
        self.filename.setText(prefix + doc.path)
        text = doc.read(self.run.path)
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

    def seek(self, row):
        if 0 <= row < len(self.indices):
            self.ops.setCurrentRow(row)

    def move_by(self, offset):
        self.seek(self.ops.currentRow() + offset)

    def stop(self):
        self.timer.stop()
        self.play.setIcon(icon("play", BG))

    def toggle(self):
        if self.timer.isActive():
            self.stop()
        elif len(self.indices) > 1:
            if self.ops.currentRow() == len(self.indices) - 1:
                self.seek(0)
            self.play.setIcon(icon("pause", BG))
            self.timer.start(self.speed.currentData())


def launch(output, path=None, screenshot=None, **filters):
    if screenshot and not QApplication.instance():
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if not any(os.environ.get(k) for k in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")):
        raise RuntimeError(
            "Trace Explorer requires a graphical session. Open this run on a desktop."
        )
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setStyle("Fusion")
    app.setFont(font())
    window = Viewer(output, path, **filters)
    if screenshot:
        window.resize(1460, 954)
        window.show()
        app.processEvents()
        image = window.grab()
        window.close()
        if not image.save(str(screenshot), "PNG"):
            raise OSError(f"Cannot write screenshot: {screenshot}")
        return 0
    window.show()
    return app.exec()
