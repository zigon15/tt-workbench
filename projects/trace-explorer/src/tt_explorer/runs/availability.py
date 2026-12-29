"""Per-model capture indicators on the Runs dashboard."""

from PySide6.QtWidgets import QGridLayout, QLabel, QWidget

from tt_explorer.analysis.availability import captured_data
from tt_explorer.ui.style import AMBER, ERROR, SUB, TEAL, font

STATES = {
    "Available": ("✓", TEAL),
    "Partial": ("◐", AMBER),
    "Missing": ("✕", ERROR),
    "N/A": ("—", SUB),
}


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
        self.columns = 0

    def display(self, path, meta):
        self.setVisible(meta is not None)
        if meta is self.current:
            return
        self.current = meta
        if meta is None:
            return
        self.title.setText("Captured data" if path else "No capture for this model")
        for label in self.labels.values():
            label.hide()
        if not path:
            return
        try:
            features = captured_data(path, meta)
        except (OSError, ValueError, KeyError, TypeError):
            self.title.setText("Capture details unavailable")
            return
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
        columns = len(widgets) if sum(widths) <= self.width() else 5
        if self.width() < 5 * max(widths):
            columns = max(1, self.width() // max(widths))
        if columns == self.columns:
            return
        self.columns = columns
        for i, widget in enumerate(widgets):
            self.grid.addWidget(widget, *divmod(i, columns))
