"""Graph view for the trace workspace."""

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QVBoxLayout,
    QWidget,
)

from tt_explorer.analysis.data import dependency_graph
from tt_explorer.ui.controls import box, button, combo
from tt_explorer.ui.help import help_button
from tt_explorer.views.graph import Diagram


class GraphView(QWidget):
    activated = Signal(object, object)

    def __init__(self, selection, config):
        super().__init__()
        self.selection = selection
        self.config = config
        layout = QVBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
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

    def save_controls(self):
        self.config["file"] = self.files.currentData()

    def display(self, new_run, changed):
        if new_run:
            with QSignalBlocker(self.files):
                previous = self.files.currentData() or self.config.get("file")
                self.files.clear()
                for name, filename in self.selection.run.graph_files if self.selection.run else ():
                    self.files.addItem(name, filename)
                self.files.setCurrentIndex(max(0, self.files.findData(previous)))
            self.graph.automatic = True
        self.graph.clear()
        self.draw_graph()

    def draw_graph(self, *_):
        if not self.selection.indices or not self.files.currentData() or self.selection.row < 0:
            return
        e = self.selection.run.events[self.selection.indices[self.selection.row]]
        selected = {
            a[k]
            for a in self.selection.run.links[e["id"]]
            for k in ("fx_id", "node_id", "forward")
            if a.get(k)
        }
        selected.update(n.removeprefix("tt_") for n in list(selected))
        filename = self.files.currentData()
        if filename not in self.selection.vertices:
            self.selection.vertices[filename] = dependency_graph(self.selection.run, filename)
        self.graph.dependencies(self.selection.vertices[filename], selected)

    def jump(self, vertex):
        candidates = []
        for pos, i in enumerate(self.selection.indices):
            links = self.selection.run.links[self.selection.run.events[i]["id"]]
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
            self.selection.seek.emit(min(candidates, key=lambda j: abs(j - self.selection.row)))
        self.activated.emit(self, vertex.stage.documents)
