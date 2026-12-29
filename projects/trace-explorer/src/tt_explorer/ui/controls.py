"""Controls for the trace workspace."""

from PySide6.QtCore import QEvent, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.ui.style import SUB, icon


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
        if index.isValid() and index.flags() & Qt.ItemFlag.ItemIsEnabled:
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


def select(box, value):
    for i in range(box.count()):
        item = box.itemData(i)
        if type(value) is type(item) and item == value:
            box.setCurrentIndex(i)
            return
    raise ValueError(f"Unsupported {box.accessibleName()}: {value!r}")
