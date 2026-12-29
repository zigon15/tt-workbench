"""Arrange independent panes around a shared trace selection."""

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QScrollArea, QSplitter, QTabBar, QVBoxLayout, QWidget

from tt_explorer.chip.pane import ChipPane
from tt_explorer.ui.controls import combo
from tt_explorer.views.checks import ChecksView
from tt_explorer.views.graph_view import GraphView
from tt_explorer.views.path_view import PathView
from tt_explorer.views.performance import Performance
from tt_explorer.views.source import SourceView

VIEWS = {
    "path": ("Op path", PathView),
    "graph": ("Data flow", GraphView),
    "chip": ("Chip / NoC", ChipPane),
    "source": ("Source", SourceView),
    "checks": ("Checks", ChecksView),
    "performance": ("Performance", Performance),
}
LAYOUTS = {
    "single": ("Single", 1, 1),
    "columns": ("Side by side", 1, 2),
    "rows": ("Stacked", 2, 1),
    "grid": ("2 × 2 grid", 2, 2),
}


def divider(orientation):
    splitter = QSplitter(orientation)
    splitter.setChildrenCollapsible(False)
    splitter.setHandleWidth(4)
    return splitter


class Pane(QWidget):
    created = Signal(object)

    def __init__(self, selection, slot, config):
        super().__init__()
        self.selection = selection
        self.slot = slot
        self.config = config
        self.config.pop("direction", None)
        self.rendered = {}
        selection.changed.connect(self.render_selection)
        selector = combo(f"View in pane {slot + 1}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        self.selector = selector
        for key, (title, _) in VIEWS.items():
            selector.addItem(title, key)
        layout.addWidget(selector)
        # Keep controls reachable even in a very small quadrant.
        self.area = QScrollArea()
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.area.setWidgetResizable(True)
        layout.addWidget(self.area, 1)
        self.pages = {}
        self.view = None

    def create_page(self, key):
        _, view = VIEWS[key]
        page = view(self.selection, self.config)
        if key == "chip":
            page.player.slot = self.slot + 1
        self.created.emit(page)
        return page

    def save_controls(self):
        for key in self.rendered:
            page = self.pages[key]
            if key in ("chip", "path", "graph"):
                page.save_controls()
            if key in ("path", "graph"):
                diagram = page.pipeline if key == "path" else page.graph
                camera = {}
                if not diagram.automatic:
                    camera["scale"] = diagram.transform().m11()
                    camera["center"] = diagram.mapToScene(diagram.viewport().rect().center())
                self.config[key] = camera
        return self.config

    def release_run(self):
        self.save_controls()
        for key in self.rendered:
            self.pages[key].display(new_run=True, changed=True)
        self.rendered.clear()

    def render_selection(self):
        if not self.view:
            return
        state = self.selection
        current = state.run, state.indices, state.row
        last = self.rendered.get(self.view)
        if current == last:
            return
        new_run = not last or last[0] is not state.run
        changed = new_run or last[1] != state.indices
        self.rendered[self.view] = current
        page = self.pages[self.view]
        page.display(new_run, changed)
        if new_run and self.view in ("graph", "path") and self.config.get(self.view):
            diagram = page.pipeline if self.view == "path" else page.graph
            camera = self.config.pop(self.view)
            diagram.automatic = False
            diagram.resetTransform()
            diagram.scale(camera["scale"], camera["scale"])
            QTimer.singleShot(0, lambda: diagram.centerOn(camera["center"]))

    def show_view(self, key):
        if self.view == key:
            return
        previous = self.area.takeWidget()
        if previous:
            previous.hide()
            previous.setParent(self)
        self.view = key
        if key is not None:
            if key not in self.pages:
                self.pages[key] = self.create_page(key)
            self.area.setWidget(self.pages[key])
            self.pages[key].show()
            with QSignalBlocker(self.selector):
                self.selector.setCurrentIndex(self.selector.findData(key))


class Workspace(QWidget):
    changed = Signal()

    def __init__(self, make_pane, picker, state):
        super().__init__()
        self.setMinimumWidth(355)
        self.picker = picker
        self.state = state
        self.mode = None
        self.profile = None
        self.views = []
        self.available = list(VIEWS)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        self.bar = QTabBar()
        self.bar.setExpanding(False)
        for title, _ in VIEWS.values():
            self.bar.addTab(title)
        layout.addWidget(self.bar)
        self.stack = divider(Qt.Orientation.Vertical)
        layout.addWidget(self.stack, 1)
        self.rows = []
        self.panes = []
        for _ in range(2):
            row = divider(Qt.Orientation.Horizontal)
            self.rows.append(row)
            self.stack.addWidget(row)
            for _ in range(2):
                i = len(self.panes)
                pane = make_pane(i)
                pane.selector.currentIndexChanged.connect(
                    lambda index, i=i: self.choose(i, list(VIEWS)[index])
                )
                row.addWidget(pane)
                self.panes.append(pane)
        for key, (title, _, _) in LAYOUTS.items():
            picker.addItem(title, key)
        picker.currentIndexChanged.connect(lambda: self.arrange(picker.currentData()))
        self.bar.currentChanged.connect(lambda index: self.choose(0, list(VIEWS)[index]))

    def configure(self, run, default, mode):
        self.save()
        self.mode = None
        self.unavailable = {}
        if not run or not run.chip:
            self.unavailable["chip"] = "Chip view requires a TT-Sim run and a Blackhole descriptor."
        elif not run.matched_traffic and not run.occupancy:
            self.unavailable["chip"] = (
                "No NoC or per-core memory records. Use Full capture for NoC traces."
            )
        if not run or not run.graph_files:
            self.unavailable["graph"] = "No saved graph or compiler IR for this capture."
        if run and not run.events:
            for key in ("path", "graph", "source", "chip"):
                self.unavailable[key] = (
                    "No operations were recorded. See Checks for capture details."
                )
        elif run and not (
            run.checks
            or run.comparison.get("gradient_steps")
            or run.meta.get("error")
            or (run.path / "logs/worker.log").is_file()
        ):
            self.unavailable["checks"] = "No numerical checks or worker log were recorded."
        self.available = [key for key in VIEWS if key not in self.unavailable]
        # A fallback for a sparse trace must not replace the user's saved chip layout.
        self.profile = "device" if run and run.chip else "host"
        if not run or not run.events:
            self.profile = "empty"
        elif "chip" in self.unavailable and run.chip:
            self.profile = "device-limited"
        with QSignalBlocker(self.bar):
            for index, key in enumerate(VIEWS):
                reason = self.unavailable.get(key, "")
                self.bar.setTabEnabled(index, not reason)
                self.bar.setTabToolTip(index, reason)
                for pane in self.panes:
                    item = pane.selector.model().item(index)
                    item.setEnabled(not reason)
                    item.setToolTip(reason)
        self.default = default
        self.arrange(mode)

    def save(self):
        if self.mode:
            self.state["layout"] = self.mode
            self.state[f"{self.profile}-{self.mode}"] = {
                "views": self.views.copy(),
                "dividers": [s.saveState() for s in [self.stack, *self.rows]],
            }
        return self.state

    def arrange(self, mode):
        self.save()
        self.mode = mode
        _, rows, cols = LAYOUTS[mode]
        saved = self.state.get(f"{self.profile}-{mode}", {})
        with QSignalBlocker(self.picker):
            self.picker.setCurrentIndex(self.picker.findData(mode))
        self.bar.setVisible(mode == "single")
        self.rows[1].setVisible(rows == 2)
        self.slots = [2 * r + c for r in range(rows) for c in range(cols)]
        for i, pane in enumerate(self.panes):
            pane.setVisible(i in self.slots)
            pane.selector.setVisible(mode != "single")
        fallback = [self.default] if mode == "single" else []
        defaults = ("path", "chip", "graph", "source", "checks", "performance")
        candidates = [*saved.get("views", []), *fallback, *defaults]
        available = [v for v in candidates if v in self.available]
        self.views = (available * len(self.slots))[: len(self.slots)]
        self.render()
        for i, splitter in enumerate([self.stack, *self.rows]):
            states = saved.get("dividers", [])
            if i >= len(states) or not splitter.restoreState(states[i]):
                splitter.setSizes([500, 500])

    def choose(self, slot, key):
        if slot not in self.slots or key not in self.available:
            return
        pos = self.slots.index(slot)
        if self.views[pos] == key:
            return
        self.views[pos] = key
        self.render()

    def render(self):
        targets = dict(zip(self.slots, self.views))
        for i, pane in enumerate(self.panes):
            pane.show_view(targets.get(i))
        with QSignalBlocker(self.bar):
            self.bar.setCurrentIndex(list(VIEWS).index(self.views[0]))
        self.changed.emit()

    def visible(self, key):
        return [pane.pages[key] for pane in self.panes if pane.view == key]

    def open_view(self, key, origin=None):
        if key not in self.available:
            return None
        if key in self.views:
            return self.visible(key)[0]
        slot = next((i for i in self.slots if self.panes[i].area.widget() is origin), 0)
        self.choose(slot, key)
        return self.panes[slot].area.widget()
