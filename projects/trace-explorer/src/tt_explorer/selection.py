"""State shared by trace pages; all positions refer to the filtered operation list."""

from PySide6.QtCore import QObject, Signal

from tt_explorer.analysis.data import kernel_document
from tt_explorer.analysis.operations import kernels
from tt_trace.traffic import DEFAULT_CAPACITY


class Selection(QObject):
    changed = Signal()
    seek = Signal(int)

    def __init__(self, clock=None, link_capacity=DEFAULT_CAPACITY):
        super().__init__()
        self.clock = clock
        self.link_capacity = link_capacity
        self.clear()

    def clear(self):
        self.run = None
        self.row = -1
        self.indices = []
        self.filters = {}
        self.documents = []
        self.vertices = {}

    def filter(self, step=None, phase=None, layer=None, query=""):
        self.filters = {"step": step, "phase": phase, "layer": layer, "query": query}
        self.indices = self.run.matching(**self.filters) if self.run else []
        self.row = -1

    def select(self, row):
        self.row = row
        self.documents = []
        if row < 0:
            return
        i = self.indices[row]
        e = self.run.events[i]
        stages = self.run.stages(i)
        self.documents = [doc for stage in stages for doc in stage.documents]
        if i in self.run.runtime:
            self.documents.extend(self.run.runtime[i].documents)
        self.documents.extend(kernel_document(kind, k) for kind, k in kernels(e))
