"""Coordinate dashboard, capture and trace views."""

import os
import sys
from pathlib import Path

from PySide6.QtCore import QEvent, QSettings, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
)

from tt_explorer.analysis.data import Run, run_choices
from tt_explorer.chip.pane import ChipPane
from tt_explorer.panes import Pane, Workspace
from tt_explorer.profiling.job import CaptureController
from tt_explorer.runs.dashboard import RunsPage
from tt_explorer.runs.menu import view_configuration
from tt_explorer.selection import Selection
from tt_explorer.ui.controls import MetricLabel, box, button, combo, label, split
from tt_explorer.ui.formatting import link_name
from tt_explorer.ui.help import help_button
from tt_explorer.ui.rich_text import browser, update_in_place
from tt_explorer.ui.style import STYLE, font, icon, palette
from tt_explorer.views.compare_dialog import CompareDialog
from tt_explorer.views.graph_view import GraphView
from tt_explorer.views.inspector import Inspector, RunStatus
from tt_explorer.views.operations import OperationPanel
from tt_explorer.views.path_view import PathView
from tt_explorer.views.performance import ExportJob, Performance
from tt_explorer.views.timeline import TimelinePanel
from tt_trace.artifacts import run_id, step_counts
from tt_trace.benchmarks import xla_mode_label
from tt_trace.traffic import DEFAULT_CAPACITY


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
        prefer_cycles = settings is None or settings.value("timelineAxis") != "steps"
        self.panel_state = settings.value("panels", {}) if settings is not None else {}
        self.workspace_state = settings.value("workspace", {}) if settings is not None else {}
        self.initial_view = view or ("chip" if link is not None else None)
        self.layout_mode = None
        self.clock = clock
        self.link_capacity = link_capacity
        self.selection = Selection(clock, link_capacity)
        self.selection.seek.connect(self.seek)
        self.export_job = None
        self.archive_job = None
        self.active_chip = None
        self.animate = QTimer(self)
        self.animate.timeout.connect(self.animate_traffic)
        base, root = box(True, spacing=1)
        base.setObjectName("base")
        self.setCentralWidget(base)
        self.profile = CaptureController(self)
        self.trace_header = self.header()
        root.addWidget(self.trace_header)
        self.inspector = Inspector()
        self.inspector.setObjectName("inspectorTabs")
        corner, buttons = box(margin=6)
        buttons.addWidget(help_button(self.inspector_topic, "Inspector"))
        self.inspector.setCornerWidget(corner)
        self.core_info = browser()
        self.core_info.anchorClicked.connect(self.inspect_traffic)
        self.inspector.inspect.connect(lambda doc: self.show_docs([doc]))
        self.operations_panel = OperationPanel()
        self.operations_panel.ops.currentRowChanged.connect(self.on_select)
        self.operations_panel.activated.connect(self.show_workspace)
        self.tabs = Workspace(self.make_pane, self.layout_picker, self.workspace_state)
        self.tabs.changed.connect(self.on_tab)
        self.body = split(
            Qt.Orientation.Horizontal,
            [self.operations_panel, self.tabs, self.inspector],
            [282, 730, 341],
            1,
        )
        self.history_panel = TimelinePanel(self.selection, prefer_cycles)
        self.history_panel.axis_changed.connect(self.operations_panel.set_axis)
        self.history_panel.size_changed.connect(self.size_timeline)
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
            ("End", lambda: self.seek(len(self.selection.indices) - 1)),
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
            if not self.selection.indices or not self.selection.run.matched_traffic:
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
            if view in self.tabs.unavailable:
                raise ValueError(self.tabs.unavailable[view])
            self.tabs.open_view(view)

    def closeEvent(self, event):
        if self.archive_job:
            event.ignore()
            return
        if not self.profile.allow_close():
            event.ignore()
            return
        if self.export_job:
            self.export_job.wait()
        for pane in self.tabs.panes:
            if "chip" in pane.pages:
                pane.pages["chip"].player.shutdown()
        if self.settings is not None:
            self.settings.setValue("geometry", self.saveGeometry())
            self.settings.setValue("panels", self.panel_state)
            self.settings.setValue("workspace", self.tabs.save())
            self.settings.setValue(
                "timelineAxis", "cycles" if self.history_panel.prefer_cycles else "steps"
            )
            for pane in self.tabs.panes:
                self.settings.setValue(f"pane{pane.slot}", pane.save_controls())
        super().closeEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_layout()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize and obj is self.vertical and self.layout_mode:
            self.size_timeline()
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
            self.panels["summary"] = self.history_panel.timeline_summary.width()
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
        return (
            "height"
            if len(self.history_panel.charts) <= 1
            else f"height-{len(self.history_panel.charts)}"
        )

    def size_timeline(self):
        if self.layout_mode is None:
            return
        available = self.vertical.height() - 1
        height = 0
        if not self.history_panel.isHidden():
            default = 164
            if len(self.history_panel.charts) > 1:
                default = min(max(164, available // 2), 80 + 105 * len(self.history_panel.charts))
            height = self.panels.get(self.height_key(), default)
        self.vertical.setSizes([max(1, available - height), height])

    def escape(self):
        if self.tabs.isHidden():
            self.show_workspace()
        elif "chip" in self.tabs.views:
            self.active_chip.pick_core(None)

    def keyPressEvent(self, event):
        if self.selection.run and "chip" in self.tabs.views and not self.tabs.isHidden():
            if event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
                self.active_chip.visible_map.zoom_at(
                    1 / 1.2 if event.key() == Qt.Key.Key_Minus else 1.2
                )
                return
            if event.key() == Qt.Key.Key_F:
                self.active_chip.visible_map.fit()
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
        self.runs_button = QPushButton("← Runs")
        self.runs_button.setAccessibleName("Back to Runs")
        self.runs_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.runs_button.clicked.connect(lambda: self.show_runs())
        self.profile.started.connect(lambda: self.runs_button.setEnabled(False))
        self.profile.completed.connect(lambda _: self.runs_button.setEnabled(True))
        row.addWidget(self.runs_button)
        self.project = MetricLabel()
        self.project.addAction(
            "View configuration…", lambda: view_configuration(self, self.run.meta)
        )
        self.project.addAction("Compare operations…", lambda: self.compare_operations())
        self.project.addAction("Optimisations…", self.optimisations)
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
        if self.trace_header.isHidden():
            return
        capture = not self.profile.progress.isHidden()
        # Keep the filters and search together. At the smallest widths the
        # steppers stay beside the project to keep the header to two rows.
        self.logo.setVisible(width >= 640)
        self.position.setVisible(width >= 600)
        self.badge.setVisible(capture or width >= 760)
        self.check_button.setVisible(not capture and width >= 760)
        self.brand.setVisible(width >= 1650)
        if capture:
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

    @property
    def run(self):
        return self.selection.run

    @property
    def indices(self):
        return self.selection.indices

    def make_pane(self, slot):
        config = self.settings.value(f"pane{slot}", {}) if self.settings is not None else {}
        pane = Pane(self.selection, slot, config)
        pane.created.connect(self.connect_view)
        return pane

    def connect_view(self, page):
        if isinstance(page, ChipPane):
            page.activated.connect(self.activate_chip)
            page.pin_changed.connect(self.update_pin)
            page.details_changed.connect(self.update_chip_details)
        elif isinstance(page, PathView):
            page.activated.connect(self.inspect_path)
        elif isinstance(page, GraphView):
            page.activated.connect(self.inspect_graph)
        elif isinstance(page, Performance):
            page.export.connect(self.export_stats)

    def inspect_path(self, origin, docs, inspect):
        if docs and (inspect or self.tabs.visible("source")):
            self.show_docs(docs, origin)
        else:
            self.inspector.setCurrentWidget(self.inspector.info)

    def inspect_graph(self, origin, docs):
        if docs:
            self.show_docs(docs, origin)
        else:
            if self.inspector.isHidden():
                self.toggle_panel("inspector", True)
            self.inspector.setCurrentWidget(self.inspector.raw)

    def activate_chip(self, pane):
        if self.active_chip is not pane:
            self.follow_chip(pane)
        self.inspector.setCurrentWidget(self.core_info)

    def update_pin(self, pane):
        if self.active_chip is pane:
            self.follow_chip(pane)

    def update_chip_details(self, pane, preserve):
        if self.active_chip is pane:
            html = pane.visible_map.description()
            if preserve:
                update_in_place(self.core_info, html)
            else:
                self.core_info.setHtml(html)

    def inspector_topic(self):
        if self.inspector.currentWidget() == self.core_info and self.active_chip:
            if self.active_chip.visible_map.selected_link:
                return "noc-link"
            return "chip-inspector"
        return self.inspector.tabText(self.inspector.currentIndex()).lower()

    def open_folder(self):
        if self.profile.action == "capture":
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Open run or suite folder", str(self.output)
        )
        if folder:
            try:
                path = Path(folder)
                if not any((path / marker).is_file() for marker in ("manifest.json", "suite.json")):
                    raise ValueError("Choose a folder containing manifest.json or suite.json.")
                self.refresh(path)
            except (OSError, KeyError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot open run", str(exc))

    def optimisations(self):
        from tt_explorer.views.optimisations import Optimisations

        dialog = Optimisations(self)
        dialog.exec()
        dialog.deleteLater()

    def compare_operations(self, baseline=None):
        dialog = CompareDialog(self, baseline)
        dialog.exec()
        dialog.deleteLater()

    def export_stats(self, filtered):
        if not self.selection.run or self.export_job:
            return
        if filtered and not self.selection.indices:
            self.status.setText("No matching calls to export")
            return
        self.export_capture(self.selection.run, self.selection.indices.copy() if filtered else None)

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
            self.runs_page.reload(keep_filters=True)
            return
        if not path:
            path = next((p for p, _ in run_choices(self.output)), None)
        self.select_run(Path(path).resolve() if path else None, step, phase, module)

    @staticmethod
    def project_name(folder, meta):
        name = (
            meta.get("name")
            or meta.get("profile", {}).get("name")
            or meta.get("model_title")
            or meta["experiment"]
        )
        if meta.get("variant"):
            name += f" · {meta['variant']}"
        if mode := xla_mode_label(meta, unknown=None):
            name += f" · TT-XLA {mode}"
        if meta.get("archive"):
            name += " · archived"
        provenance = meta.get("provenance", {})
        commit = provenance.get("repositories", {}).get("workbench", {}).get("commit")
        suffix = " · dirty" if provenance.get("dirty") else ""
        return (f"{name} · {commit[:8]}" if commit else f"{name} / {run_id(folder)}") + suffix

    def show_project(self, title):
        self.project.display(title)
        policy = Qt.ContextMenuPolicy
        self.project.setContextMenuPolicy(
            policy.ActionsContextMenu if self.run else policy.NoContextMenu
        )
        self.project.setMinimumWidth(min(80, self.project.full_width))
        self.project.setMaximumWidth(self.project.full_width)

    def show_runs(self, path=None):
        if self.profile.action == "capture":
            return
        if path:
            self.runs_page.reload(path)
        elif self.run:
            self.runs_page.return_from_trace(self.run.path)
        else:
            self.runs_page.reload(self.profile.path, keep_filters=True)
        self.release_capture()
        self.setWindowTitle("Runs · Trace Explorer")
        self.set_capture_visible(False, dashboard=True)
        self.runs_page.runs.setFocus()

    def set_capture_visible(self, visible, dashboard=False):
        self.trace_header.setVisible(not dashboard)
        for group in (self.navigation, self.filters, self.view_controls):
            group.setVisible(not visible)
        self.vertical.setVisible(not visible and not dashboard)
        self.runs_page.setVisible(dashboard)
        self.profile.progress.setVisible(visible)
        self.wrap_header(self.width())

    def release_capture(self):
        """Release the previous selection, including cached views in hidden panes."""
        self.animate.stop()
        self.status.hide()
        self.selection.clear()
        self.active_chip = None
        with QSignalBlocker(self.operations_panel.ops):
            self.operations_panel.ops.clear()
        self.operations_panel.set_axis(None)
        self.inspector.display(None, None)
        self.core_info.clear()
        self.check_button.display(None)
        self.history_panel.release_run()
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
        if config.get("frontend") == "crank":
            backend += f" · Crank {config.get('execution', 'eager')}"
        elif config.get("stack") == "aligned":
            backend += " · XLA aligned"
        precision = {"float32": "FP32", "bfloat16": "BF16"}.get(config.get("precision"))
        self.badge.setText(f"{backend}   ·   {precision}" if precision else backend)
        self.badge.setToolTip("")
        self.profile.progress.start(values)

    def select_run(self, path, step=None, phase=None, module=None):
        if self.profile.action == "capture":
            return
        if not self.profile.progress.isHidden() or not self.runs_page.isHidden():
            self.set_capture_visible(False)
        self.selection.clear()
        if path:
            try:
                self.selection.run = Run(path, link_capacity=self.link_capacity)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.empty(f"Cannot load run: {exc}")
                return
        if self.selection.run is None:
            self.empty("No runs found")
            return
        r = self.selection.run
        meta = r.meta
        self.show_project(self.project_name(r.path, meta))
        self.project.setToolTip(
            f"{self.project.full}\n{r.path}\nRight-click for configuration and comparison"
        )
        self.setWindowTitle(f"{meta['experiment']}  ·  {run_id(r.path)}  —  Trace Explorer")
        dtype = {"float32": "FP32", "bfloat16": "BF16"}.get(meta.get("precision"), "")
        backend = "CPU" if r.cpu else "TT-Sim"
        if meta.get("frontend") == "crank":
            backend += f" · Crank {meta['execution']}"
        elif meta.get("stack") == "aligned":
            backend += " · XLA aligned"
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
        self.active_chip = None
        self.history_panel.load_run(r)
        default = "chip" if r.matched_traffic else "path"
        self.configure_workspace(default if r.events else "checks")
        self.filter_events(initial=True)
        self.on_tab()

    def configure_workspace(self, default):
        run = self.selection.run
        chip = bool(run and run.chip and (run.matched_traffic or run.occupancy))
        mode = self.tabs.mode or self.workspace_state.get("layout")
        if self.initial_view:
            mode = "single"
        if not mode:
            mode = "columns" if chip and default != "checks" and self.width() >= 1200 else "single"
        with QSignalBlocker(self.tabs):
            self.tabs.configure(run, default, mode)
            if "checks" in self.tabs.unavailable:
                self.check_button.setEnabled(False)
                self.check_button.setToolTip(self.tabs.unavailable["checks"])
            if self.initial_view:
                self.tabs.open_view(self.initial_view)
                self.initial_view = None
            elif not self.selection.run:
                self.tabs.open_view("path")
            elif not self.selection.run.events:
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
        r = self.selection.run
        self.selection.filter(
            self.step.currentData(),
            self.phase.currentData(),
            self.layer.currentData(),
            self.search.text().strip(),
        )
        self.operations_panel.display(r, self.indices)
        self.history_panel.show_selection()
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

    def on_select(self, row):
        self.selection.select(row)
        count = len(self.indices)
        self.position.setText(f"{row + 1}  /  {count}")
        self.wrap_header(self.width())
        self.prev.setEnabled(row > 0)
        self.next.setEnabled(0 <= row < count - 1)
        self.history_panel.set_position(row)
        self.inspector.display(self.run, self.selection.index)
        self.selection.changed.emit()

    def on_tab(self, *_):
        if self.layout_mode is not None:
            self.update_layout()
        self.selection.changed.emit()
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
            self.core_info.setHtml(pane.visible_map.description())
        link = pane.visible_map.selected_link if pane else None
        self.history_panel.follow_link(link, pane.link_history if link else {})

    def inspect_traffic(self, url):
        if self.active_chip:
            bar = self.core_info.verticalScrollBar()
            offset = bar.value()
            self.active_chip.inspect_traffic(url)
            if url.scheme() == "flow":
                bar.setValue(offset)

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
            if pane:
                pane.show_documents(docs)

    def seek(self, row):
        if 0 <= row < len(self.indices):
            self.operations_panel.ops.setCurrentRow(row)

    def move_by(self, offset):
        self.seek(self.operations_panel.ops.currentRow() + offset)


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
