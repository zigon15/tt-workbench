"""PySide6 workspace for stepping through a recorded run."""

import json
import os
import sys
from itertools import pairwise
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, QSettings, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QShortcut, QTextCursor, QTextFormat
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tt_topology import Link
from tt_trace.artifacts import load, run_id, step_counts
from tt_trace.traffic import DEFAULT_CAPACITY, MapMetrics, transfer_bytes

from .chip import ChipMap, link_name, rate_text
from .dashboard import RunsPage
from .data import (
    Document,
    Run,
    dependency_graph,
    kernel_document,
    kernels,
    run_choices,
    short_op,
    size_text,
)
from .file_menu import FileMenu
from .graph import Diagram
from .help import (
    FABRICS,
    MAP_VIEWS,
    PATH_SCOPES,
    PATH_VIEWS,
    STAGE_HELP,
    explain_options,
    help_button,
)
from .map_controls import MapControls
from .op_path import OperationPath
from .panes import Pane, Workspace
from .path_data import COMPILER_STAGES, MODES
from .performance import ExportJob, Performance, TimelineSummary
from .profile_job import CaptureController
from .style import ERROR, NETWORKS, SELECTED, SHARED, STYLE, SUB, TEXT, font, icon, palette
from .widgets import STACKS, EventDelegate, Inspector, RunStatus, Timeline, browser, update_in_place

CHARTS = {
    "cycles": "Duration",
    "gap_cycles": "Gap",
    "ops_per_cycle": "Throughput",
    "ops_per_byte": "Intensity",
    "padding_pct": "Padding",
    "live_bytes": "Footprint",
    "busiest_link_bpt": "Busiest link",
    "compute": "Compute",
    "transfer": "Transfer",
    "utilization": "Core use",
    "noc": "NoC rate",
    "noc-link": "NoC rate",
}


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


def button(symbol, hint, callback=None):
    w = QToolButton()
    w.setIcon(icon(symbol))
    w.setIconSize(QSize(18, 18))
    w.setFixedSize(30, 30)
    w.setObjectName(symbol)
    w.setToolTip(hint)
    w.setAccessibleName(hint)
    w.setCursor(Qt.CursorShape.PointingHandCursor)
    if callback is not None:
        w.clicked.connect(callback)
    return w


class Selector(QComboBox):
    short_names = None

    def initStyleOption(self, option):
        super().initStyleOption(option)
        if (
            self.short_names
            and self.fontMetrics().horizontalAdvance(option.currentText) > self.width() - 42
        ):
            option.currentText = self.short_names.get(self.currentData(), option.currentText)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(SUB), 1.5))
        x, y = self.width() - 14, self.height() // 2
        p.drawLine(x - 4, y - 2, x, y + 2)
        p.drawLine(x, y + 2, x + 4, y - 2)


class MetricLabel(QLabel):
    """Keep the value visible when the full legend no longer fits."""

    def __init__(self):
        super().__init__()
        self.setObjectName("sub")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.full = self.compact = ""
        self.full_width = 0

    def display(self, text, compact="", *, rich=False):
        self.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
        self.full, self.compact = text, compact
        self.setText(text)
        self.full_width = self.sizeHint().width()
        self.setToolTip(text)
        self.fit_text()

    def fit_text(self):
        if self.width() >= self.full_width:
            self.setText(self.full)
        else:
            self.setText(
                self.fontMetrics().elidedText(
                    self.compact or self.full, Qt.TextElideMode.ElideRight, self.width()
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_text()


class MetricSelector(Selector):
    """Keep the popup open while toggling metrics, in selection order."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.keys = []
        self.setAccessibleName("Chart metrics")
        self.setFixedWidth(215)
        self.currentIndexChanged.connect(lambda: self.select([self.currentData()]))

    def showPopup(self):
        super().showPopup()
        self.view().viewport().installEventFilter(self)
        self.view().installEventFilter(self)

    def initStyleOption(self, option):
        super().initStyleOption(option)
        if len(self.keys) > 1:
            suffix = "metrics selected" if self.width() >= 165 else "charts"
            option.currentText = f"{len(self.keys)} {suffix}"

    def select(self, keys):
        self.keys = keys
        with QSignalBlocker(self):
            self.setCurrentIndex(self.findData(keys[0]))
            for i in range(self.count()):
                checked = self.itemData(i) in keys
                state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                self.setItemData(i, state, Qt.ItemDataRole.CheckStateRole)
        names = [self.itemText(self.findData(k)) for k in keys]
        self.setToolTip("Select one or more metrics:\n" + "\n".join(names))
        self.update()
        self.changed.emit()

    def toggle(self, index):
        if index.isValid():
            key = self.itemData(index.row())
            if key not in self.keys:
                self.select([*self.keys, key])
            elif len(self.keys) > 1:
                self.select([k for k in self.keys if k != key])
            self.view().setCurrentIndex(index)

    def eventFilter(self, obj, event):
        if (
            event.type() == QEvent.Type.MouseButtonRelease
            and obj is self.view().viewport()
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self.toggle(self.view().indexAt(event.position().toPoint()))
            return True
        if (
            event.type() in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress)
            and obj is self.view()
            and event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            # Qt otherwise commits the highlighted row as a single selection on Enter.
            if event.type() == QEvent.Type.ShortcutOverride:
                event.accept()
            elif event.key() == Qt.Key.Key_Space:
                self.toggle(self.view().currentIndex())
            else:
                self.hidePopup()
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Space):
            self.showPopup()
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event):
        event.ignore()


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


class ChipControls(QWidget):
    """Wrap the chip controls as the user drags the workspace splitters."""

    def __init__(self, filters, metrics):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 4, 6, 2)
        row.setSpacing(4)
        row.addWidget(filters, 4)
        row.addWidget(metrics, 5)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        direction = QBoxLayout.Direction
        self.layout().setDirection(
            direction.TopToBottom if self.width() < 700 else direction.LeftToRight
        )


class WindowFrame(QMainWindow):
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
        settings=None,
        link_capacity=DEFAULT_CAPACITY,
    ):
        super().__init__()
        self.setWindowTitle("Trace Explorer")
        self.setWindowIcon(icon("logo"))
        self.setFont(font())
        self.setPalette(palette())
        self.setStyleSheet(STYLE)
        self.output = Path(output)
        self.settings = settings
        self.prefer_cycles = settings is None or settings.value("timelineAxis") != "steps"
        self.panel_state = settings.value("panels", {}) if settings is not None else {}
        self.workspace_state = settings.value("workspace", {}) if settings is not None else {}
        self.initial_view = view or ("chip" if link is not None else None)
        self.layout_mode = None
        self.clock = clock
        self.link_capacity = link_capacity
        self.run = None
        self.export_job = None
        self.indices = []
        self.documents = []
        self.active_chip = None
        self.animate = QTimer(self)
        self.animate.timeout.connect(self.animate_traffic)
        base, root = box(True, spacing=1)
        base.setObjectName("base")
        self.setCentralWidget(base)
        root.addWidget(self.header())
        self.inspector = Inspector()
        self.inspector.setObjectName("inspectorTabs")
        corner, buttons = box(margin=6)
        buttons.addWidget(help_button(self.inspector_topic, "Inspector"))
        self.inspector.setCornerWidget(corner)
        self.core_info = browser()
        self.core_info.anchorClicked.connect(self.inspect_traffic)
        self.inspector.inspect.connect(lambda doc: self.show_docs([doc]))
        self.operations_panel = self.operations()
        self.tabs = Workspace(
            lambda i: TracePane(self, i), self.layout_picker, self.workspace_state
        )
        self.tabs.changed.connect(self.on_tab)
        self.body = split(
            Qt.Orientation.Horizontal,
            [self.operations_panel, self.tabs, self.inspector],
            [282, 730, 341],
            1,
        )
        self.history_panel = self.history()
        self.vertical = split(
            Qt.Orientation.Vertical, [self.body, self.history_panel], [696, 164], 0
        )
        root.addWidget(self.vertical, 1)
        self.vertical.installEventFilter(self)
        self.body.splitterMoved.connect(self.remember_sizes)
        self.vertical.splitterMoved.connect(self.remember_sizes)
        self.history_panel.splitterMoved.connect(self.remember_sizes)
        self.status = label("", "status")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        root.addWidget(self.status)
        root.addWidget(self.profile.progress, 1)
        self.runs_page = RunsPage(self)
        root.addWidget(self.runs_page, 1)
        self.setMinimumSize(520, 560)
        geometry = settings.value("geometry") if settings is not None else None
        if not geometry or not self.restoreGeometry(geometry):
            size = QApplication.primaryScreen().availableGeometry().size()
            self.resize(min(1510, int(size.width() * 0.94)), min(980, int(size.height() * 0.93)))
        for key, fn in [
            ("Left", lambda: self.move_by(-1)),
            ("Right", lambda: self.move_by(1)),
            ("Ctrl+F", self.search.setFocus),
            ("Ctrl+O", self.open_folder),
            ("Ctrl+N", self.profile.primary),
            ("Ctrl+E", lambda: self.export_stats(True)),
            ("Escape", self.escape),
            ("Home", lambda: self.seek(0)),
            ("End", lambda: self.seek(len(self.indices) - 1)),
        ]:
            parent = self if key in ("Ctrl+N", "Ctrl+O") else self.vertical
            QShortcut(QKeySequence(key), parent, activated=fn)
        if path is None and step is None and not (view or link or phase or module):
            self.show_runs()
        else:
            self.refresh(path, step, phase, module)
        if link is not None:
            if view and view != "chip":
                raise ValueError("--link requires the chip view")
            if not self.indices or not self.run.traffic:
                raise ValueError("No NoC traffic recorded for this selection")
            view = "chip"
            self.active_chip.pick_link(link)
            if not self.active_chip.chip_map.history:
                raise ValueError(
                    f"No recorded payload routes use {link_name(link)} in this selection"
                )
            if not self.active_chip.commands:
                self.seek(self.active_chip.chip_map.history[0][0])
        if view:
            if view == "chip" and (not self.run or not self.run.chip):
                raise ValueError("Chip view requires a TT-Sim run and a Blackhole descriptor")
            self.tabs.open_view(view)

    def closeEvent(self, event):
        if not self.profile.allow_close():
            event.ignore()
            return
        if self.export_job:
            self.export_job.wait()
        if self.settings is not None:
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("panels", self.panel_state)
            self.settings.setValue("workspace", self.tabs.save())
            self.settings.setValue("timelineAxis", "cycles" if self.prefer_cycles else "steps")
            for pane in self.tabs.panes:
                self.settings.setValue(f"pane{pane.slot}", pane.save_controls())
        super().closeEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_layout()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize:
            if obj is self.vertical and self.layout_mode:
                self.size_timeline()
            elif obj is self.timeline_header:
                self.wrap_timeline(event.size().width())
        return super().eventFilter(obj, event)

    def update_layout(self):
        width = self.width()
        self.wrap_header(width)
        if width >= 1200:
            mode = "wide"
        elif width >= 900:
            mode = "compact"
        elif width >= 700:
            mode = "narrow"
        else:
            mode = "single"
        short = self.height() < 700
        columns = self.tabs.mode in ("columns", "grid")
        if self.layout_mode == (mode, short, columns):
            return
        self.layout_mode = mode, short, columns
        # Keep manual choices separate so snapping never overwrites the wide layout.
        self.panels = self.panel_state.setdefault(mode + ("-split" if columns else ""), {})
        timeline = self.panel_buttons["timeline"]
        timeline.setEnabled(not short)
        timeline.setToolTip(
            "Timeline · 700 px minimum height" if short else timeline.accessibleName()
        )
        self.apply_panels()

    def remember_sizes(self):
        if self.sender() is self.history_panel:
            self.panels["summary"] = self.timeline_summary.width()
            return
        left, _, right = self.body.sizes()
        if not self.tabs.isHidden():
            if left:
                self.panels["left"] = left
            if right:
                self.panels["right"] = right
        if self.sender() is self.vertical and not self.history_panel.isHidden():
            self.panels[self.height_key()] = self.history_panel.height()

    def toggle_panel(self, name, checked):
        self.panels[name] = checked
        if checked and name != "timeline" and self.width() < 900:
            other = "inspector" if name == "operations" else "operations"
            self.panels[other] = False
        self.apply_panels()

    def apply_panels(self):
        mode, short, columns = self.layout_mode
        room = not columns or mode == "wide"
        operations = self.panels.get("operations", room and mode != "single")
        inspector = self.panels.get("inspector", room and mode in ("wide", "compact"))
        history = self.panels.get("timeline", mode != "single") and not short
        single = mode == "single" and (operations or inspector)
        self.tabs.setVisible(not single)
        self.operations_panel.setVisible(operations)
        self.inspector.setVisible(inspector)
        self.history_panel.setVisible(history)
        self.panel_buttons["operations"].setChecked(operations)
        self.panel_buttons["inspector"].setChecked(inspector)
        self.panel_buttons["timeline"].setChecked(history)
        roomy = mode == "wide" and not columns
        left = self.panels.get("left", 282 if roomy else 196) if operations else 0
        right = self.panels.get("right", 341 if roomy else 275) if inspector else 0
        self.body.setSizes([left, max(355, self.width() - left - right - 2), right])
        summary = self.panels.get("summary", 270)
        self.history_panel.setSizes([max(1, self.width() - summary - 1), summary])
        self.size_timeline()

    def height_key(self):
        # A saved single-chart height is too short for the default three charts.
        return "height" if len(self.charts) <= 1 else f"height-{len(self.charts)}"

    def size_timeline(self):
        available = self.vertical.height() - 1
        height = 0
        if not self.history_panel.isHidden():
            default = 164
            if len(self.charts) > 1:
                default = min(max(164, available // 2), 80 + 105 * len(self.charts))
            height = self.panels.get(self.height_key(), default)
        self.vertical.setSizes([max(1, available - height), height])

    def escape(self):
        if self.tabs.isHidden():
            self.show_workspace()
        elif "chip" in self.tabs.views:
            self.active_chip.pick_core(None)

    def keyPressEvent(self, event):
        if self.run and "chip" in self.tabs.views and not self.tabs.isHidden():
            if event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
                self.active_chip.chip_map.zoom_at(
                    1 / 1.2 if event.key() == Qt.Key.Key_Minus else 1.2
                )
                return
            if event.key() == Qt.Key.Key_F:
                self.active_chip.chip_map.fit()
                return
        super().keyPressEvent(event)

    def show_workspace(self):
        if self.tabs.isHidden():
            self.panels.update(operations=False, inspector=False)
            self.apply_panels()

    def header(self):
        w, rows = box(True, margin=8, spacing=6)
        self.top = QHBoxLayout()
        self.second = QHBoxLayout()
        for line in (self.top, self.second):
            line.setSpacing(8)
            rows.addLayout(line)

        self.run_controls, row = box(spacing=6)
        self.logo = QLabel()
        self.logo.setPixmap(icon("logo").pixmap(29, 29))
        self.logo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        row.addWidget(self.logo)
        self.brand = label("Trace Explorer", "brand")
        row.addWidget(self.brand)
        self.profile = CaptureController(self)
        self.file_menu = FileMenu(self, self.profile)
        row.addWidget(self.file_menu)
        self.project = MetricLabel()
        row.addWidget(self.project, 1)
        self.badge = label("Offline", "tag")
        self.badge.setFixedHeight(30)
        row.addWidget(self.badge)
        self.check_button = RunStatus()
        self.check_button.setFixedHeight(self.badge.height())
        self.check_button.clicked.connect(lambda: self.tabs.open_view("checks"))
        row.addWidget(self.check_button)
        row.addStretch()
        self.top.addWidget(self.run_controls, 1)
        self.navigation, row = box(spacing=5)
        self.prev = button("prev", "Previous operation  ←", lambda: self.move_by(-1))
        self.next = button("next", "Next operation  →", lambda: self.move_by(1))
        row.addWidget(self.prev)
        row.addWidget(self.next)
        self.position = label("0 / 0")
        self.position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.position.setMinimumWidth(70)
        row.addWidget(self.position)
        self.top.addWidget(self.navigation)
        self.filters = self.filter_controls()
        self.top.addWidget(self.filters, 1)

        self.view_controls, row = box(spacing=6)
        self.layout_picker = combo("Workspace layout", 136)
        row.addWidget(self.layout_picker)
        self.panel_buttons = {}
        for i, name in enumerate(("operations", "inspector", "timeline"), 1):
            key = f"Ctrl+{i}"
            toggle = button(
                name,
                f"Toggle {name}  {key}",
                lambda checked, name=name: self.toggle_panel(name, checked),
            )
            toggle.setCheckable(True)
            QShortcut(QKeySequence(key), self.view_controls, activated=toggle.click)
            self.panel_buttons[name] = toggle
            row.addWidget(toggle)
        self.top.addWidget(self.view_controls)
        return w

    def filter_controls(self):
        w, row = box(spacing=6)
        self.step = combo("Training step")
        self.phase = combo("Training pass")
        self.phase.addItem("Both passes", None)
        self.phase.addItem("Forward", "forward")
        self.phase.addItem("Backward", "backward")
        self.layer = combo("Module or attribution")
        for field, minimum, preferred in (
            (self.step, 103, 110),
            (self.phase, 128, 138),
            (self.layer, 104, 157),
        ):
            field.setMinimumWidth(minimum)
            field.setMaximumWidth(preferred)
            field.currentIndexChanged.connect(self.filter_events)
            row.addWidget(field)
        row.addStretch()
        self.search = QLineEdit()
        self.search.setMinimumWidth(130)
        self.search.setMaximumWidth(305)
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setPlaceholderText("Search")
        self.search.setToolTip("Find an operation, kernel or dispatch ID · Ctrl+F")
        self.search.textChanged.connect(self.filter_events)
        row.addWidget(self.search, 1)
        return w

    def wrap_header(self, width):
        capture = not self.profile.progress.isHidden()
        dashboard = hasattr(self, "runs_page") and not self.runs_page.isHidden()
        # Keep the filters and search together. At the smallest widths the
        # steppers stay beside the project to keep the header to two rows.
        self.logo.setVisible(width >= 640)
        self.position.setVisible(width >= 600)
        self.badge.setVisible(not dashboard and (capture or width >= 760))
        self.check_button.setVisible(not dashboard and not capture and width >= 760)
        self.brand.setVisible(width >= 1650)
        if capture or dashboard:
            return
        groups = (self.run_controls, self.navigation, self.filters, self.view_controls)
        required = sum(group.minimumSizeHint().width() for group in groups)
        required += 16 + 3 * self.top.spacing()
        wrapped = width < required
        move_navigation = wrapped and width >= 760
        if move_navigation != (self.second.indexOf(self.navigation) >= 0):
            if move_navigation:
                self.second.insertWidget(0, self.navigation)
            else:
                self.top.insertWidget(1, self.navigation)
        if wrapped != (self.second.indexOf(self.filters) >= 0):
            if wrapped:
                self.second.addWidget(self.filters, 1)
            else:
                self.top.insertWidget(2, self.filters, 1)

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
        self.op_delegate = EventDelegate(self.ops)
        self.ops.setItemDelegate(self.op_delegate)
        self.ops.setMouseTracking(True)
        self.ops.setUniformItemSizes(True)
        self.ops.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.ops.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.ops.currentRowChanged.connect(self.on_select)
        self.ops.itemClicked.connect(self.show_workspace)
        self.ops.itemActivated.connect(self.show_workspace)
        col.addWidget(self.ops)
        return w


class PaneWidgets(Pane):
    """Build only the views used in this pane. Keep hidden views for later switches."""

    def __init__(self, host, slot):
        super().__init__(combo(f"View in pane {slot + 1}"))
        self.host = host
        self.slot = slot
        self.config = host.settings.value(f"pane{slot}", {}) if host.settings is not None else {}
        self.config.pop("direction", None)  # Older layouts could hide reads or writes.
        self.docs = []
        self.link_history = {}
        self.commands = []
        self.rendered = {}

    def create_page(self, key):
        return {
            "path": self.path_view,
            "graph": self.graph_view,
            "chip": self.chip_view,
            "source": self.source_view,
            "checks": self.checks_view,
            "performance": self.performance_view,
        }[key]()

    def performance_view(self):
        self.performance = Performance(combo("Group performance statistics"))
        self.performance.seek.connect(self.host.seek)
        self.performance.export.connect(self.host.export_stats)
        return self.performance

    def path_view(self):
        path_page, layout = box(True)
        self.pipeline = OperationPath()
        self.pipeline.activated.connect(self.select_branch)
        bar, row = box(margin=6, spacing=4)
        self.path_mode = combo("Op path view")
        for key, name in MODES.items():
            self.path_mode.addItem(name, key)
        explain_options(self.path_mode, PATH_VIEWS)
        mode = self.config.get("mode", "layered")
        self.path_mode.setCurrentIndex(max(0, self.path_mode.findData(mode)))
        self.path_mode.currentIndexChanged.connect(self.draw_path)
        row.addWidget(self.path_mode, 3)
        self.scope = combo("Scope")
        for name, key in (("Model", "model"), ("Layer", "layer"), ("Operation", "operation")):
            self.scope.addItem(name, key)
        explain_options(self.scope, PATH_SCOPES)
        self.scope.setCurrentIndex(max(0, self.scope.findData(self.config.get("scope", "model"))))
        self.scope.currentIndexChanged.connect(self.draw_path)
        row.addWidget(self.scope, 2)
        stages = button("stages", "Visible stages")
        menu = self.stages_menu = QMenu(stages)
        menu.setToolTipsVisible(True)
        self.pipeline.hidden_stages = set(self.config.get("hidden", []))
        for name in (*COMPILER_STAGES, "Kernels"):
            action = menu.addAction(name)
            action.setToolTip(STAGE_HELP[name])
            action.setCheckable(True)
            action.setChecked(name not in self.pipeline.hidden_stages)
            action.toggled.connect(
                lambda visible, name=name: self.pipeline.set_stage(name, visible)
            )
        stages.setMenu(menu)
        stages.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        row.addWidget(stages)
        row.addWidget(button("minus", "Zoom out", lambda: self.pipeline.zoom(0.8)))
        row.addWidget(
            button(
                "fit",
                "Fit path · Drag to pan · Ctrl+wheel to zoom",
                lambda: self.pipeline.fit(full=True),
            )
        )
        row.addWidget(button("plus", "Zoom in", lambda: self.pipeline.zoom(1.25)))
        layout.addWidget(bar)
        layout.addWidget(self.pipeline)
        return path_page

    def graph_view(self):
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
        row.addWidget(help_button("graph", "Data flow"))
        layout.addWidget(bar)
        layout.addWidget(self.graph)
        return graph_page

    def chip_view(self):
        self.chip_page, layout = box(True)
        filters, row = box(spacing=4)
        self.map_mode = combo("Map view")
        self.map_mode.addItem("Physical routes", "links")
        self.map_mode.addItem("Shared routes", "shared")
        self.map_mode.addItem("Direct connections", "endpoints")
        self.map_mode.short_names = {"links": "Physical", "shared": "Shared", "endpoints": "Direct"}
        self.map_mode.view().setMinimumWidth(184)
        explain_options(self.map_mode, MAP_VIEWS)
        row.addWidget(self.map_mode, 3)
        self.network = combo("NoC fabric")
        self.network.addItem("Both NoCs", None)
        self.network.addItem("NoC 0", 0)
        self.network.addItem("NoC 1", 1)
        explain_options(self.network, FABRICS)
        for key, item in (("map", self.map_mode), ("network", self.network)):
            item.setCurrentIndex(self.config.get(key, 0))
            item.currentIndexChanged.connect(self.change_map)
        row.addWidget(self.network, 2)
        self.map_controls = MapControls(
            combo, self.config.get("metrics", {}), self.host.link_capacity
        )
        self.map_controls.changed.connect(self.change_metrics)
        layout.addWidget(ChipControls(filters, self.map_controls))
        actions, row = box(spacing=5)
        row.setContentsMargins(6, 0, 6, 2)
        self.chip_title = MetricLabel()
        self.chip_title.setObjectName("heading")
        row.addWidget(self.chip_title, 1)
        row.addWidget(self.map_controls.legend, 2)
        self.clear_core = QPushButton("Reset")
        self.clear_core.setToolTip("Clear pinned link or tile")
        self.clear_core.clicked.connect(lambda: self.pick_core(None))
        self.source_only = QPushButton("Source only")
        self.source_only.setCheckable(True)
        self.source_only.setToolTip("Outgoing transfers")
        self.source_only.toggled.connect(self.change_map)
        self.chip_map = ChipMap()
        self.zoom_label = label("100%")
        self.zoom_label.setToolTip("Chip zoom")
        self.chip_map.zoom_changed.connect(lambda value: self.zoom_label.setText(f"{value}%"))
        row.addWidget(self.zoom_label)
        row.addWidget(button("fit", "Fit chip  F", self.chip_map.fit))
        row.addWidget(help_button("chip", "Chip"))
        layout.addWidget(actions)
        self.chip_map.picked.connect(self.pick_core)
        self.chip_map.link_picked.connect(self.pick_link)
        self.chip_map.pair_picked.connect(self.pick_pair)
        self.chip_map.focused.connect(self.activate_chip)
        layout.addWidget(self.chip_map, 1)
        self.flow = label("")
        self.flow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.flow.setWordWrap(True)
        self.flow_detail = self.flow_rates = ""
        self.chip_map.preview_changed.connect(self.display_flow)
        layout.addWidget(self.flow)
        layout.addWidget(self.map_controls.peaks)
        bar, row = box(margin=4, spacing=5)
        self.tx_prev = button(
            "prev", "Previous transfer", lambda: self.transfer.setValue(self.transfer.value() - 1)
        )
        self.tx_next = button(
            "next", "Next transfer", lambda: self.transfer.setValue(self.transfer.value() + 1)
        )
        self.transfer = QSlider(Qt.Orientation.Horizontal)
        self.transfer.setToolTip("Transfer index")
        self.transfer.valueChanged.connect(self.select_transfer)
        self.tx_position = label("All")
        self.tx_all = QPushButton("Show all")
        self.tx_all.clicked.connect(lambda: self.transfer.setValue(0))
        for item in (self.tx_prev, self.tx_next, self.transfer, self.tx_position, self.tx_all):
            row.addWidget(item)
        row.addWidget(self.source_only)
        row.addWidget(self.clear_core)
        layout.addWidget(bar)
        return self.chip_page

    def source_view(self):
        self.code_page, layout = box(True)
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
        return self.code_page

    def checks_view(self):
        self.check_page, layout = box(True, margin=12, spacing=10)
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
        return self.check_page


class Viewer(WindowFrame):
    def inspector_topic(self):
        if self.inspector.currentWidget() == self.core_info and self.active_chip:
            if self.active_chip.chip_map.selected_link:
                return "noc-link"
            return "chip-inspector"
        return self.inspector.tabText(self.inspector.currentIndex()).lower()

    def chart_topic(self):
        if len(self.series.keys) > 1:
            return "metrics"
        key = self.series.currentData()
        return key if key in CHARTS else "memory"

    def history(self):
        w, col = box(True)
        w.setMinimumWidth(280)
        self.timeline_header, header = box(margin=9, spacing=6)
        controls, row = box(spacing=10)
        header.addWidget(controls, 0, Qt.AlignmentFlag.AlignLeft)
        self.plot_name = label("Memory", "heading")
        row.addWidget(self.plot_name)
        row.addWidget(help_button(self.chart_topic, "Timeline"))
        self.series = MetricSelector()
        self.series.changed.connect(self.set_series)
        row.addWidget(self.series)
        axes, buttons = box()
        self.steps_button = QPushButton("Steps")
        self.cycles_button = QPushButton("Cycles")
        self.steps_button.setToolTip("Give every operation the same width in execution order")
        for control in (self.steps_button, self.cycles_button):
            control.setObjectName(control.text().lower())
            control.setCheckable(True)
            control.setAutoExclusive(True)
            control.setCursor(Qt.CursorShape.PointingHandCursor)
            control.clicked.connect(self.choose_axis)
            buttons.addWidget(control)
        row.addWidget(axes)
        details, values = box(spacing=10)
        header.addWidget(details, 1)
        self.memory_value = MetricLabel()
        values.addWidget(self.memory_value, 1)
        self.order_caption = label("", "caption")
        values.addWidget(self.order_caption)
        self.timeline_header.installEventFilter(self)
        self.timeline = Timeline()
        self.timeline.scrub.connect(self.seek)
        self.charts = []
        self.chart_scroll = QScrollArea()
        self.chart_scroll.setMinimumHeight(98)
        self.chart_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.chart_scroll.setWidgetResizable(True)
        self.chart_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content, self.chart_column = box(True)
        self.chart_scroll.setWidget(content)
        col.addWidget(self.timeline_header)
        col.addWidget(self.chart_scroll, 1)
        self.timeline_summary = TimelineSummary()
        return split(Qt.Orientation.Horizontal, [w, self.timeline_summary], [1080, 270], 0)

    def wrap_timeline(self, width):
        # The divider can leave the toolbar narrow even in a wide window.
        self.plot_name.setVisible(width >= 510)
        self.series.setFixedWidth(min(215, max(100, width - 180)))
        direction = QBoxLayout.Direction
        self.timeline_header.layout().setDirection(
            direction.TopToBottom if width < 710 else direction.LeftToRight
        )

    def choose_axis(self):
        self.prefer_cycles = self.cycles_button.isChecked()
        self.update_axis()
        self.chart_label()

    def update_axis(self):
        spans = [self.run.cycles[i] for i in self.indices]
        timed = [span for span in spans if span]
        missing = sum(not span or span.end is None for span in spans)
        reason = ""
        if missing == len(spans):
            reason = "No complete TT-Metal kernel timing for this selection"
        elif len({self.run.events[i].get("device") for i in self.indices}) > 1:
            reason = "Choose operations from one device to use its cycle counter"
        elif any((a.end or a.start) > b.start for a, b in pairwise(timed)):
            reason = "Overlapping or out-of-order dispatches cannot share this cycle axis"
        active = self.prefer_cycles and not reason
        self.cycles_button.setEnabled(not reason)
        self.cycles_button.setToolTip(
            reason or "Simulated cycles since reset · width = kernel span"
        )
        (self.cycles_button if active else self.steps_button).setChecked(True)
        self.order_caption.setText(f"{missing} INCOMPLETE" if active and missing else "")
        self.order_caption.setVisible(bool(self.order_caption.text()))
        self.op_delegate.cycles = self.run.cycles if active else None
        self.ops.viewport().update()
        for chart, _ in self.charts:
            chart.set_axis(spans if active else [])

    def open_folder(self):
        if self.profile.action == "capture":
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Open run containing manifest.json", str(self.output)
        )
        if folder:
            try:
                self.refresh(Path(folder))
            except (OSError, KeyError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot open run", str(exc))

    def export_stats(self, filtered):
        if not self.run or self.export_job:
            return
        if filtered and not self.indices:
            self.status.setText("No matching calls to export")
            return
        self.export_capture(self.run, self.indices.copy() if filtered else None)

    def export_capture(self, capture, indices=None):
        if self.export_job:
            return
        scope = "filtered" if indices is not None else "full"
        folder = capture if isinstance(capture, Path) else capture.path
        path, _ = QFileDialog.getSaveFileName(
            self,
            f"Export {scope} optimization report",
            f"{run_id(folder)}-{scope}.zip",
            "Optimization report (*.zip)",
        )
        if not path:
            return
        job = ExportJob(capture, path, indices, self.clock, self.link_capacity)
        self.export_job = job
        self.status.setText(f"Exporting {path}…")
        self.status.show()
        job.finished.connect(self.export_finished)
        job.start()

    def export_finished(self):
        job = self.export_job
        self.export_job = None
        if job.error:
            self.status.setText("Export failed")
            QMessageBox.warning(self, "Cannot export statistics", job.error)
        else:
            self.status.setText(f"Exported {job.destination}")
        self.status.setToolTip(self.status.text())
        job.deleteLater()

    def refresh(self, path=None, step=None, phase=None, module=None):
        if path and (Path(path) / "suite.json").is_file():
            self.show_runs(Path(path).resolve())
            return
        if not path and not self.runs_page.isHidden():
            self.show_runs()
            return
        choices = dict(run_choices(self.output))
        if path:
            path = Path(path).resolve()
            if path not in choices:
                choices[path] = load(path / "manifest.json")
        self.saved_runs = {
            folder: f"{self.project_name(folder, meta)}   ·   {meta['status']}"
            for folder, meta in choices.items()
        }
        self.select_run(path or next(iter(choices), None), step, phase, module)

    @staticmethod
    def project_name(folder, meta):
        name = meta.get("name") or meta.get("profile", {}).get("name") or meta["experiment"]
        suffix = " · dirty" if meta.get("provenance", {}).get("dirty") else ""
        return f"{name} / {run_id(folder)}{suffix}"

    def show_project(self, title):
        self.project.display(title)
        self.project.setMinimumWidth(min(80, self.project.full_width))
        self.project.setMaximumWidth(self.project.full_width)

    def show_runs(self, path=None):
        if self.profile.action == "capture":
            return
        self.release_capture()
        self.setWindowTitle("Runs · Trace Explorer")
        self.show_project("Trace Explorer  /  Profiling")
        self.runs_page.reload(path if isinstance(path, Path) else None)
        self.set_capture_visible(False, dashboard=True)

    def update_run_list(self):
        self.saved_runs = {
            folder: f"{self.project_name(folder, meta)}   ·   {meta['status']}"
            for folder, meta in run_choices(self.output)
        }
        self.status.setText("No runs found" if not self.runs_page.entries else "")
        self.status.setVisible(not self.runs_page.entries)

    def set_capture_visible(self, visible, dashboard=False):
        for group in (self.navigation, self.filters, self.view_controls, self.vertical):
            group.setVisible(not visible and not dashboard)
        self.runs_page.setVisible(dashboard)
        self.profile.progress.setVisible(visible)
        self.wrap_header(self.width())

    def release_capture(self):
        """Release the previous selection, including cached views in hidden panes."""
        self.animate.stop()
        self.status.hide()
        self.run = self.selected_path = self.active_chip = None
        self.indices = []
        self.documents = []
        self.vertices = {}
        self.graph_files = []
        with QSignalBlocker(self.ops):
            self.ops.clear()
        self.op_delegate.cycles = None
        self.inspector.display(None, None)
        self.core_info.clear()
        self.check_button.display(None)
        for chart, _ in self.charts:
            chart.configure(None, [], chart.series)
            chart.set_axis([])
            chart.link_history = {}
        for pane in self.tabs.panes:
            pane.release_run()

    def show_capture(self, values):
        self.set_capture_visible(True)
        self.release_capture()
        name = values.get("name") or values.get("experiment", "Suite")
        self.setWindowTitle(f"{name}  ·  Profile capture  —  Trace Explorer")
        self.show_project(name)
        config = values.get("profiles", [values])[0]
        backend = "TT-Sim" if config.get("backend") == "ttsim" else "CPU"
        precision = {"float32": "FP32", "bfloat16": "BF16"}.get(config.get("precision"))
        self.badge.setText(f"{backend}   ·   {precision}" if precision else backend)
        self.badge.setToolTip("")
        self.profile.progress.start(values)

    def select_run(self, path, step=None, phase=None, module=None):
        if self.profile.action == "capture":
            return
        if not self.profile.progress.isHidden() or not self.runs_page.isHidden():
            self.set_capture_visible(False)
        self.selected_path = path
        self.run = None
        if path:
            try:
                self.run = Run(path, link_capacity=self.link_capacity)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.empty(f"Cannot load run: {exc}")
                return
        if self.run is None:
            self.empty("No runs found")
            return
        r = self.run
        meta = r.meta
        self.show_project(self.project_name(r.path, meta))
        self.setWindowTitle(f"{meta['experiment']}  ·  {run_id(r.path)}  —  Trace Explorer")
        dtype = {"float32": "FP32", "bfloat16": "BF16"}.get(meta.get("precision"), "")
        backend = "CPU" if r.cpu else "TT-Sim"
        self.badge.setText(f"{backend}   ·   {dtype}" if dtype else backend)
        excluded = meta.get("mock_dispatches")
        self.badge.setToolTip(
            f"Excluded {excluded} compiler mock dispatches from this run." if excluded else ""
        )
        self.check_button.display(r)
        self.status.hide()
        with (
            QSignalBlocker(self.step),
            QSignalBlocker(self.phase),
            QSignalBlocker(self.layer),
            QSignalBlocker(self.search),
            QSignalBlocker(self.series),
        ):
            self.search.clear()
            self.step.clear()
            self.step.addItem("All steps", None)
            warmup, _, total_steps = step_counts(meta)
            for n in range(total_steps):
                self.step.addItem(f"Step {n}" + (" · warm-up" if n < warmup else ""), n)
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
            self.series.addItem("Compute · MOp", "compute")
            if r.traffic:
                self.series.addItem("Data transfer · bytes", "transfer")
                self.series.addItem("Core utilization · %", "utilization")
                self.series.addItem("NoCs · payload rate", "noc")
            if any(r.cycles):
                self.series.addItem("Duration · cycles", "cycles")
                self.series.addItem("Throughput · Op/cycle", "ops_per_cycle")
                self.series.addItem("Dispatch gap · cycles", "gap_cycles")
            if r.traffic:
                self.series.addItem("Intensity · Op/byte", "ops_per_byte")
                self.series.addItem("Busiest link · B/tick", "busiest_link_bpt")
            if not r.cpu:
                self.series.addItem("Padding overhead · %", "padding_pct")
            if r.pools:
                self.series.addItem("Tracked live bytes", "live_bytes")
            self.series.select(["noc", "compute", "transfer"] if r.traffic else ["compute"])
            self.graph_files = []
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
                self.graph_files.append((names.get(file.stem, file.stem), f"graphs/{file.name}"))
            for file in sorted({op["file"] for op in r.ir}):
                self.graph_files.append((Path(file).name, file))
        self.vertices = {}
        self.active_chip = None
        self.timeline.link_history = {}
        default = "chip" if r.traffic else "path"
        self.configure_workspace(default if r.events else "checks")
        self.filter_events(initial=True)
        self.on_tab()

    def configure_workspace(self, default):
        chip = bool(self.run and self.run.chip)
        mode = self.tabs.mode or self.workspace_state.get("layout")
        if self.initial_view:
            mode = "single"
        if not mode:
            mode = "columns" if chip and default != "checks" and self.width() >= 1200 else "single"
        with QSignalBlocker(self.tabs):
            self.tabs.configure(chip, default, mode)
            if self.initial_view:
                self.tabs.open_view(self.initial_view)
                self.initial_view = None
            elif not self.run:
                self.tabs.open_view("path")
            elif not self.run.events:
                self.tabs.open_view("checks")

    def empty(self, text):
        self.setWindowTitle("Trace Explorer")
        self.show_project("No run open")
        self.status.setText(text)
        self.status.setToolTip(text)
        self.status.show()
        self.badge.setText("Offline")
        self.badge.setToolTip("")
        self.check_button.display(None)
        self.configure_workspace("path")
        self.active_chip = None
        self.filter_events()
        self.on_tab()

    def filter_events(self, *_, initial=False):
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
        filtered = r is not None and len(self.indices) < len(r.events)
        self.total.setText(f"{len(self.indices)} / {len(r.events)}" if filtered else "")
        self.total.setVisible(filtered)
        self.timeline_summary.display(r, self.indices)
        self.op_delegate.step_starts = {
            i
            for pos, i in enumerate(self.indices)
            if not pos or r.events[i]["step"] != r.events[self.indices[pos - 1]]["step"]
        }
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

    def build_charts(self, keys):
        while self.chart_column.count():
            widget = self.chart_column.takeAt(0).widget()
            if widget is not self.timeline:
                widget.hide()
                widget.deleteLater()
        self.charts.clear()
        multi = len(keys) > 1
        self.plot_name.setText("Timeline" if multi else CHARTS.get(keys[0], "Memory"))
        for n, key in enumerate(keys):
            chart = self.timeline if n == 0 else Timeline()
            chart.set_axes(top=n == 0, bottom=n == len(keys) - 1 or len(keys) > 3)
            if n:
                chart.scrub.connect(self.seek)
                chart.current = self.timeline.current
            value = self.memory_value
            if multi:
                head, row = box(spacing=10)
                row.setContentsMargins(12, 3, 12, 0)
                row.addWidget(label(self.series.itemText(self.series.findData(key)), "metric"))
                row.addWidget(help_button(key if key in CHARTS else "memory", "Timeline"))
                value = MetricLabel()
                row.addWidget(value, 1)
                self.chart_column.addWidget(head)
            self.chart_column.addWidget(chart, chart.minimumHeight())
            self.charts.append((chart, value))
        if self.layout_mode is not None:
            self.size_timeline()

    def set_series(self):
        keys = self.series.keys or [None]
        if [chart.series for chart, _ in self.charts] != keys:
            self.build_charts(keys)
        for (chart, _), key in zip(self.charts, keys):
            chart.link_history = self.timeline.link_history
            chart.configure(self.run, self.indices, key)
        self.update_axis()
        self.chart_label()

    def chart_label(self):
        pos = self.timeline.current
        if len(self.charts) > 1:
            text = ""
            if 0 <= pos < len(self.indices):
                i = self.indices[pos]
                text = f"#{i + 1}   {short_op(self.run.events[i]['operation'])}"
                if self.timeline.cycles:
                    span = self.timeline.cycles[pos]
                    if span and span.duration is not None:
                        text += f"   ·   {span.duration:,} cycles"
                    else:
                        text += "   ·   Incomplete timing"
            self.memory_value.display(text)
        for chart, value in self.charts:
            self.metric_value(chart, value, pos)

    def metric_value(self, chart, label, pos):
        if not 0 <= pos < len(self.indices):
            label.display("")
            return
        pool = self.run.pools.get(chart.series)
        if chart.details:
            current = chart.display_value(chart.values[pos])
            detail = chart.details[pos]
            label.display(f"{current}   ·   {detail}" if detail else current, current)
            return
        if chart.segments:
            names, colors = STACKS[chart.series]
            values = chart.segments[pos] or (None, None)
            fmt = rate_text if chart.is_rate else size_text
            legend = " &nbsp; ".join(
                f"<span style='color:{color}'>■ {name} &nbsp; {fmt(amount)}</span>"
                for name, amount, color in zip(names, values, colors)
            )
            total = (
                rate_text(chart.values[pos], self.clock or self.run.clock)
                if chart.is_rate
                else size_text(chart.values[pos])
            )
            label.display(
                f"{legend} &nbsp; · &nbsp; Total {total}", fmt(chart.values[pos]), rich=True
            )
            return
        if chart.is_rate:
            current = rate_text(chart.values[pos], self.clock or self.run.clock)
            label.display(f"{current}    /    Dispatch average", rate_text(chart.values[pos]))
            return
        current = size_text(chart.values[pos])
        legend = (
            f"Tracked peak  {size_text(pool.peak)}" if pool else "Estimated I/O · includes views"
        )
        label.display(f"{current}    /    {legend}", current)

    def on_select(self, row):
        count = len(self.indices)
        self.position.setText(f"{row + 1}  /  {count}")
        self.wrap_header(self.width())
        self.prev.setEnabled(row > 0)
        self.next.setEnabled(0 <= row < count - 1)
        for chart, _ in self.charts:
            chart.current = row
            chart.update()
        self.chart_label()
        if row < 0:
            self.inspector.display(None, None)
            self.documents = []
            self.refresh_panes()
            return
        i = self.indices[row]
        e = self.run.events[i]
        stages = self.run.stages(i)
        self.documents = [doc for stage in stages for doc in stage.documents]
        if i in self.run.runtime:
            self.documents.extend(self.run.runtime[i].documents)
        self.documents.extend(kernel_document(kind, k) for kind, k in kernels(e))
        self.inspector.display(self.run, i)
        self.refresh_panes()

    def refresh_panes(self):
        for pane in self.tabs.panes:
            if pane.view:
                pane.render_selection()

    def on_tab(self, *_):
        if self.layout_mode is not None:
            self.update_layout()
        self.refresh_panes()
        chips = self.tabs.visible("chip")
        if chips:
            if self.active_chip not in chips:
                self.follow_chip(chips[0])
            if self.inspector.indexOf(self.core_info) < 0:
                self.inspector.insertTab(0, self.core_info, "Chip")
                self.inspector.setCurrentWidget(self.core_info)
            self.animate.start(55)
        elif self.inspector.indexOf(self.core_info) >= 0:
            self.animate.stop()
            self.inspector.removeTab(self.inspector.indexOf(self.core_info))
            self.follow_chip(None)

    def follow_chip(self, pane):
        """Only the active chip pane supplies the shared inspector and link chart."""
        self.active_chip = pane
        if pane:
            self.core_info.setHtml(pane.chip_map.description())
        link = pane.chip_map.selected_link if pane else None
        self.timeline.link_history = pane.link_history if link else {}
        with QSignalBlocker(self.series):
            old = self.series.findData("noc-link")
            keys = [k for k in self.series.keys if k != "noc-link"]
            if old >= 0:
                self.series.removeItem(old)
            if link:
                self.series.addItem(link_name(link), "noc-link")
                if len(self.series.keys) == 1:
                    keys.clear()
                keys.insert(0, "noc-link")
        if old >= 0 or link:
            self.series.select(keys or ["noc"])

    def inspect_traffic(self, url):
        if self.active_chip:
            self.active_chip.inspect_traffic(url)

    def animate_traffic(self):
        for pane in self.tabs.visible("chip"):
            chip = pane.chip_map
            routes = chip.preview or chip.overview
            if (
                chip.show_arrows
                and routes.pulses
                and chip.isVisible()
                and (chip.inspecting or not chip.dense)
            ):
                chip.progress = (chip.progress + 0.033) % 1
                chip.update()

    def show_docs(self, docs, origin=None):
        if docs:
            self.show_workspace()
            pane = self.tabs.open_view("source", origin)
            if docs[0] not in pane.docs:
                pane.docs.extend(docs)
            pane.populate_docs(pane.docs.index(docs[0]))

    def seek(self, row):
        if 0 <= row < len(self.indices):
            self.ops.setCurrentRow(row)

    def move_by(self, offset):
        self.seek(self.ops.currentRow() + offset)


class TracePane(PaneWidgets):
    """The run and event selection belong to the window; view state belongs here."""

    @property
    def run(self):
        return self.host.run

    @property
    def indices(self):
        return self.host.indices

    @property
    def ops(self):
        return self.host.ops

    def release_run(self):
        self.save_controls()
        if "path" in self.rendered:
            self.pipeline.clear()
        if "graph" in self.rendered:
            self.graph.clear()
        if "chip" in self.rendered:
            self.chip_map.group = None
            self.link_history = {}
            self.filter_traffic()
        if "performance" in self.rendered:
            self.performance.display(None, [], -1, True)
        if "checks" in self.rendered:
            self.show_checks()
        if "source" in self.rendered:
            self.follow_source()
        self.rendered.clear()

    def save_controls(self):
        if "path" in self.rendered:
            self.config.update(
                mode=self.path_mode.currentData(),
                scope=self.scope.currentData(),
                hidden=sorted(self.pipeline.hidden_stages),
            )
        if "graph" in self.rendered:
            self.config["file"] = self.files.currentData()
        for key in ("path", "graph"):
            if key in self.rendered:
                diagram = self.pipeline if key == "path" else self.graph
                camera = {}
                if not diagram.automatic:
                    camera["scale"] = diagram.transform().m11()
                    camera["center"] = diagram.mapToScene(diagram.viewport().rect().center())
                self.config[key] = camera
        if "chip" in self.rendered:
            chip = self.chip_map
            link = chip.selected_link
            pair = chip.selected_pair
            self.config.update(
                map=self.map_mode.currentIndex(),
                metrics=self.map_controls.settings(),
                network=self.network.currentIndex(),
                zoom=chip.zoom,
                offset=chip.offset,
                tile=list(chip.selected) if chip.selected else [],
                source_only=self.source_only.isChecked(),
                link=[link.noc, *link.start, *link.end] if link else [],
                pair=[*pair[0], *pair[1], pair[2]] if pair else [],
                chip_run=str(self.rendered["chip"][0].path),
            )
        return self.config

    def load_chip(self):
        chip = self.chip_map
        chip.chip = self.run.chip
        chip.clock = self.host.clock or self.run.clock
        chip.mode = self.map_mode.currentData()
        chip.fit()
        chip.zoom = max(1, min(8, self.config.get("zoom", 1)))
        chip.pan(self.config.get("offset", QPointF()))
        self.zoom_label.setText(f"{chip.zoom:.0%}")
        chip.selected = chip.selected_link = chip.selected_pair = None
        self.link_history = {}
        if self.config.get("chip_run") == str(self.run.path):
            tile = tuple(self.config.get("tile", []))
            if tile in chip.chip.tiles:
                chip.selected = tile
            if self.config.get("link") and self.indices:
                noc, x, y, dx, dy = self.config["link"]
                chip.selected_link = Link(noc, (x, y), (dx, dy))
                device = self.run.events[self.indices[self.ops.currentRow()]]["device"]
                self.link_history = self.run.stats.link_history(device, chip.selected_link)
            elif self.config.get("pair") and chip.mode == "endpoints":
                x, y, dx, dy, noc = self.config["pair"]
                chip.selected_pair = (x, y), (dx, dy), noc
        with QSignalBlocker(self.source_only):
            self.source_only.setChecked(bool(chip.selected and self.config.get("source_only")))

    def render_selection(self):
        row = self.ops.currentRow()
        selection = (self.run, self.indices, row)
        last = self.rendered.get(self.view)
        if last == selection:
            return
        new_run = not last or last[0] is not self.run
        self.rendered[self.view] = selection
        if self.view == "checks":
            if new_run:
                self.show_checks()
        elif self.view == "performance":
            self.performance.display(
                self.run, self.indices, row, new_run or last[1] != self.indices
            )
        elif self.view == "path":
            if row < 0:
                self.pipeline.clear("No matching operations" if self.run else "No run selected")
            else:
                self.draw_path()
        elif self.view == "graph":
            if new_run:
                with QSignalBlocker(self.files):
                    previous = self.files.currentData() or self.config.get("file")
                    self.files.clear()
                    for name, filename in self.host.graph_files if self.run else ():
                        self.files.addItem(name, filename)
                    self.files.setCurrentIndex(max(0, self.files.findData(previous)))
                self.graph.automatic = True
            self.graph.clear()
            self.draw_graph()
        elif self.view == "source":
            self.follow_source()
        elif self.view == "chip":
            if new_run:
                self.load_chip()
            event = self.run.events[self.indices[row]] if row >= 0 else {}
            self.chip_map.group = self.run.traffic.get(
                (event.get("device"), event.get("dispatch_id"))
            )
            self.filter_traffic()
        if new_run and self.view in ("graph", "path") and self.config.get(self.view):
            diagram = self.pipeline if self.view == "path" else self.graph
            camera = self.config.pop(self.view)
            diagram.automatic = False
            diagram.resetTransform()
            diagram.scale(camera["scale"], camera["scale"])
            QTimer.singleShot(0, lambda: diagram.centerOn(camera["center"]))

    def show_checks(self):
        if not self.run:
            self.checks.setRowCount(0)
            self.check_title.setText("No run selected")
            self.output_log.clear()
            return
        title = self.run.meta.get("error") or f"CPU reference   /   {self.host.check_button.text()}"
        self.check_title.setText(title)
        self.checks.setRowCount(len(self.run.checks))
        for row, check in enumerate(self.run.checks):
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

    def draw_path(self):
        for action in self.stages_menu.actions():
            action.setEnabled(
                action.text() == "Kernels" or self.path_mode.currentData() != "timeline"
            )
        row = self.ops.currentRow()
        if 0 <= row < len(self.indices):
            self.pipeline.display(
                self.run,
                self.indices,
                self.indices[row],
                self.scope.currentData(),
                self.path_mode.currentData(),
            )

    def select_branch(self, index, stage, inspect):
        if index not in self.indices:
            return
        self.host.seek(self.indices.index(index))
        sources = self.host.tabs.visible("source")
        if stage.documents and (inspect or sources):
            self.host.show_docs(stage.documents, self)
        else:
            self.host.inspector.setCurrentWidget(self.host.inspector.info)

    def activate_chip(self):
        if self.host.active_chip is not self:
            self.host.follow_chip(self)
        self.host.inspector.setCurrentWidget(self.host.core_info)

    def select_transfer(self, pos):
        self.activate_chip()
        self.show_transfer(pos)

    def pick_core(self, point, source=False):
        self.unpin()
        self.chip_map.selected = point
        with QSignalBlocker(self.source_only):
            self.source_only.setChecked(source)
        self.filter_traffic()
        self.activate_chip()

    def inspect_traffic(self, url):
        action = url.scheme()
        if action == "clear":
            self.pick_core(None)
        elif action == "shared":
            self.chip_map.expand_shared = not self.chip_map.expand_shared
            update_in_place(self.host.core_info, self.chip_map.description())
        elif action == "link":
            noc, x, y, dx, dy = map(int, url.path().split(","))
            self.pick_link(Link(noc, (x, y), (dx, dy)))
        elif action == "flow":
            bar = self.host.core_info.verticalScrollBar()
            offset = bar.value()
            self.select_flow(None if url.path() == "all" else int(url.path()))
            bar.setValue(offset)
        elif action == "op":
            self.host.seek(int(url.path()))
        else:
            self.pick_core(tuple(map(int, url.path().split(","))), source=True)

    def change_map(self):
        self.unpin()
        self.chip_map.mode = self.map_mode.currentData()
        self.filter_traffic()
        self.activate_chip()

    def unpin(self):
        self.chip_map.selected_link = None
        self.chip_map.selected_pair = None
        self.link_history = {}
        if self.host.active_chip is self:
            self.host.follow_chip(self)

    def pick_pair(self, pair):
        preview = self.chip_map.preview if pair and pair == self.chip_map.hover_pair else None
        self.unpin()
        self.chip_map.selected = None
        self.chip_map.selected_pair = pair
        with QSignalBlocker(self.source_only):
            self.source_only.setChecked(False)
        self.filter_traffic(preview=preview)
        self.activate_chip()

    def pick_link(self, link):
        preview = self.chip_map.preview if link and link == self.chip_map.hover_link else None
        self.unpin()
        if link is not None and self.indices:
            self.chip_map.selected = None
            self.chip_map.selected_link = link
            with QSignalBlocker(self.source_only):
                self.source_only.setChecked(False)
            device = self.run.events[self.indices[self.ops.currentRow()]]["device"]
            self.link_history = self.run.stats.link_history(device, link)
        self.filter_traffic(preview=preview)
        self.host.follow_chip(self)
        self.activate_chip()

    def filter_traffic(self, *_, preview=None):
        chip = self.chip_map
        chip.network = self.network.currentData()
        self.source_only.setVisible(chip.selected is not None)
        commands = []
        if chip.group:
            for t in chip.group.transfers:
                if chip.network is not None and t.noc != chip.network:
                    continue
                if chip.selected and chip.selected != t.issuer and chip.selected not in t.peers:
                    continue
                if self.source_only.isChecked() and t.source != chip.selected:
                    continue
                commands.append(t)
        self.selection_data = MapMetrics()
        if self.run and self.ops.currentRow() >= 0 and (chip.group or self.run.core_pools):
            index = self.indices[self.ops.currentRow()]
            subset = commands if chip.group and len(commands) != len(chip.group.transfers) else None
            self.selection_data = self.run.stats.chip_metrics(index, subset)
        self.all_commands = chip.load_commands(commands, self.selection_data)
        self.selection_count = len(commands)
        chip.history = []
        if chip.selected_link:
            for pos, i in enumerate(self.indices):
                volume = self.link_history.get(i)
                if volume:
                    event = self.run.events[i]
                    layer = "+".join(self.run.modules[i]) or short_op(event["operation"])
                    title = f"#{event['dispatch_id']} · {layer} · {event['step']} {event['phase']}"
                    chip.history.append((pos, title, volume))
            chip.history.sort(key=lambda item: -item[2])
        # Removing a tile pin can reveal larger flows on the same link. Keep
        # the route the user actually hovered when they clicked it.
        index = 0 if chip.choices else None
        if preview:
            flow = preview.flows[0]
            for i, choice in enumerate(chip.choices):
                if (choice.source, choice.targets) == (flow.source, flow.targets):
                    index = i
                    break
        self.select_flow(index)

    def select_flow(self, index):
        """Keep the pinned link's history while isolating all commands of a flow."""
        chip = self.chip_map
        chip.flow_index = index
        self.commands = self.all_commands if index is None else chip.choices[index].commands
        with QSignalBlocker(self.transfer):
            self.transfer.setRange(0, len(self.commands))
            self.transfer.setValue(0)
        self.show_transfer(0)

    def change_metrics(self):
        """Style changes preserve the selected transfer, pin, camera and call filters."""
        previous = self.chip_map.heat_mode
        self.apply_metrics(self.chip_map.map_data)
        if self.chip_map.heat_mode != previous:
            self.refresh_flow()
        self.activate_chip()

    def apply_metrics(self, data):
        controls = self.map_controls
        chip = self.chip_map
        peaks = self.run.stats.map_maxima(self.indices) if data.tiles else {}
        chip.configure_metrics(data, controls, peaks)

    def show_transfer(self, pos):
        chip = self.chip_map
        count = len(self.commands)
        self.tx_position.setText(f"{pos or 'All'} / {count}")
        self.tx_prev.setEnabled(pos > 0)
        self.tx_next.setEnabled(pos < count)
        self.transfer.setEnabled(count > 0)
        self.tx_all.setEnabled(pos > 0)
        transfers = self.commands[pos - 1 : pos] if pos else self.commands
        data = self.selection_data
        if len(transfers) != self.selection_count:
            data = self.run.stats.chip_metrics(self.indices[self.ops.currentRow()], transfers)
        chip.set_transfers(transfers, data, single=bool(pos))
        self.clear_core.setVisible(chip.pinned or bool(pos))
        self.apply_metrics(data)
        if self.host.active_chip is self:
            self.host.core_info.setHtml(chip.description())
        self.refresh_flow()

    def refresh_flow(self):
        chip = self.chip_map
        peaks = self.map_controls.peaks
        self.flow_detail = self.flow_rates = ""
        if chip.heat_mode == "combined" or not chip.group:
            peaks.hide()
        if not chip.chip or not self.indices or self.ops.currentRow() < 0:
            self.chip_title.display("")
            self.flow.clear()
            return
        i = self.indices[self.ops.currentRow()]
        event = self.run.events[i]
        dispatch = f"#{event.get('dispatch_id', '—')}"
        operation = short_op(event["operation"])
        title = f"{operation}  ·  {dispatch}"
        self.chip_title.display(title, f"{dispatch}  {operation}")
        self.chip_title.setToolTip(f"{chip.chip.arch} / {title}")
        self.flow.setTextFormat(Qt.TextFormat.RichText)
        if chip.group:
            reads, writes = transfer_bytes(chip.transfers)
            nets = chip.group.summary(chip.transfers)["networks"]
            rates = [rate_text(net["bytes_per_tick"], chip.clock) for net in nets]
            if chip.selected_link:
                mode = f"Pinned {link_name(chip.selected_link)}"
            elif chip.mode != "endpoints":
                shared = sum(use["shared"] for use in chip.loads.values())
                mode = (
                    f"<span style='color:{SHARED}'>{shared} shared</span> / {len(chip.loads)} links"
                )
            else:
                mode = "Core I/O (KiB)" if chip.dense else "Source → destination"
            detail = (
                f"{len(chip.group.cores)} recorded cores   ·   {size_text(reads)} read   ·   "
                f"{size_text(writes)} written   ·   {mode}"
            )
            if chip.heat_mode == "combined":
                self.flow_rates = (
                    f"<br><span style='color:{NETWORKS[0]}'>● NoC 0 &nbsp; {rates[0]}</span>  &nbsp; "
                    f"<span style='color:{NETWORKS[1]}'>● NoC 1 &nbsp; {rates[1]}</span>"
                )
            else:
                peaks.display(chip.map_data.peak_pressure(), rates)
        else:
            source = "Saved" if chip.chip.captured else "Local reference"
            detail = f"{source} topology · No matching traffic"
        self.flow_detail = detail
        self.display_flow()

    def display_flow(self):
        summary = self.chip_map.flow_summary()
        self.flow.setText((summary or self.flow_detail) + self.flow_rates)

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
        if filename not in self.host.vertices:
            self.host.vertices[filename] = dependency_graph(self.run, filename)
        self.graph.dependencies(self.host.vertices[filename], selected)

    def jump(self, vertex):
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
            self.host.seek(min(candidates, key=lambda j: abs(j - self.ops.currentRow())))
        if vertex.stage.documents:
            self.host.show_docs(vertex.stage.documents, self)
        else:
            if self.host.inspector.isHidden():
                self.host.toggle_panel("inspector", True)
            self.host.inspector.setCurrentWidget(self.host.inspector.raw)

    def follow_source(self):
        self.docs = self.host.documents.copy()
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
    settings = None if screenshot else QSettings("TT Workbench", "Trace Explorer")
    window = Viewer(output, path, settings=settings, **filters)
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
