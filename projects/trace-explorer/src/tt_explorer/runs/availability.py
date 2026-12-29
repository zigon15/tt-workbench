"""Per-model capture indicators on the Runs dashboard."""

from PySide6.QtCore import QObject, QThreadPool, QTimer, Signal, Slot
from PySide6.QtWidgets import QGridLayout, QLabel, QWidget

from tt_explorer.analysis.availability import CHECKING, captured_data, inspect_memory
from tt_explorer.ui.style import AMBER, ERROR, SUB, TEAL, font

STATES = {
    "Checking": ("…", SUB),
    "Available": ("✓", TEAL),
    "Partial": ("◐", AMBER),
    "Missing": ("✕", ERROR),
    "N/A": ("—", SUB),
}


class MemoryCheck(QObject):
    finished = Signal(object, object)

    def __init__(self, path, meta, pending):
        super().__init__()
        self.path, self.meta, self.pending = path, meta, pending
        self.cancelled = False

    def run(self):
        if not self.cancelled:
            result = inspect_memory(self.path, self.meta, self.pending, lambda: self.cancelled)
            if not self.cancelled:
                self.finished.emit(self, result)


class CapturedData(QWidget):
    def __init__(self):
        super().__init__()
        self.setAccessibleName("Captured data")
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(14)
        self.grid.setVerticalSpacing(4)
        self.title = QLabel("Captured data")
        self.title.setFont(font(13, True))
        self.title.setToolTip(
            "Availability for the current model. See Checks for numerical results."
        )
        self.grid.addWidget(self.title, 0, 0)
        self.labels = {}
        self.current = None
        self.path = None
        self.columns = 0
        self.check = None
        # Skip intermediate selections during keyboard navigation.
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self.start_check)

    def display(self, path, meta):
        self.setVisible(meta is not None)
        if meta is self.current and path == self.path:
            return
        self.delay.stop()
        if self.check:
            self.check.cancelled = True
            self.check = None
        self.current, self.path = meta, path
        if meta is None:
            return
        self.title.setText("Captured data" if path else "No capture for this model")
        for label in self.labels.values():
            label.hide()
        if not path:
            return
        try:
            features = captured_data(path, meta, quick=True)
        except (OSError, ValueError, KeyError, TypeError):
            self.title.setText("Capture details unavailable")
            return
        self.show_features(features)
        pending = [key for key, feature in features.items() if feature is CHECKING]
        if pending:
            self.check = MemoryCheck(path, meta, pending)
            self.check.finished.connect(self.checked)
            if self.isVisible():
                self.delay.start(100)

    def hideEvent(self, event):
        self.delay.stop()
        if self.check:
            self.check.cancelled = True
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        if self.check:
            if self.check.cancelled:
                self.check = MemoryCheck(self.path, self.current, self.check.pending)
                self.check.finished.connect(self.checked)
            self.delay.start(100)

    def start_check(self):
        if self.check:
            QThreadPool.globalInstance().start(self.check.run)

    @Slot(object, object)
    def checked(self, check, features):
        if check is self.check and not check.cancelled:
            self.check = None
            self.show_features(features)

    def show_features(self, features):
        for name, feature in features.items():
            if name not in self.labels:
                label = self.labels[name] = QLabel(self)
                label.setMinimumWidth(1)
            label = self.labels[name]
            mark, color = STATES[feature.state]
            label.setText(f'<b style="color:{color}">{mark}</b>&nbsp; {name}')
            label.setAccessibleName(f"{name}: {feature.state}")
            label.setAccessibleDescription(feature.detail)
            label.setToolTip(f"{name} · {feature.state}\n{feature.detail}")
            label.show()
        self.reflow()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.reflow()

    def reflow(self):
        if not self.labels:
            return
        widgets = [self.title, *self.labels.values()]
        widths = [w.sizeHint().width() + self.grid.horizontalSpacing() for w in widgets]
        columns = next(
            (
                n
                for n in (len(widgets), 6, 4, 3, 2)
                if n <= len(widgets) and sum(max(widths[i::n]) for i in range(n)) <= self.width()
            ),
            1,
        )
        if columns == self.columns:
            return
        self.columns = columns
        for i, widget in enumerate(widgets):
            self.grid.addWidget(widget, *divmod(i, columns))
