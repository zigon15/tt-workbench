"""Filtered operation list and timing annotations."""

from PySide6.QtCore import QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.analysis.operations import short_op
from tt_explorer.ui.controls import box, label
from tt_explorer.ui.style import (
    AMBER,
    BLUE,
    BRIGHT,
    EDGE,
    HOVER,
    MUTED,
    SELECTED,
    SUB,
    TEXT,
    font,
    phase_color,
)

LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


class EventDelegate(QStyledItemDelegate):
    ROW_HEIGHT = 50
    cycles = None
    step_starts = ()

    def sizeHint(self, option, index):
        return QSize(180, self.ROW_HEIGHT)

    def paint(self, p, option, index):
        number, event, modules = index.data(Qt.ItemDataRole.UserRole)
        active = option.state & QStyle.StateFlag.State_Selected
        hover = option.state & QStyle.StateFlag.State_MouseOver
        accent = phase_color(event["phase"])
        p.save()
        p.translate(option.rect.topLeft())
        width = option.rect.width()
        if active or hover:
            p.fillRect(0, 0, width, self.ROW_HEIGHT, QColor(SELECTED if active else HOVER))
        if active:
            p.fillRect(0, 0, 3, self.ROW_HEIGHT, QColor(BRIGHT))
        p.setFont(font(11, mono=True))
        p.setPen(QColor(BRIGHT if active else MUTED))
        p.drawText(QRectF(6, 0, 32, self.ROW_HEIGHT), RIGHT, str(number + 1).zfill(2))
        title_width = width - 67
        if number in self.step_starts:
            p.setFont(font(11, True))
            badge = f"Step {event['step']}"
            badge_width = p.fontMetrics().horizontalAdvance(badge) + 12
            title_width -= badge_width + 4
            p.setPen(QColor(BLUE))
            p.drawLine(3, 0, width, 0)
            p.drawText(QRectF(width - badge_width - 10, 4, badge_width, 20), RIGHT, badge)
        p.setFont(font(13, True))
        p.setPen(QColor(BRIGHT if active else TEXT))
        title = p.fontMetrics().elidedText(
            short_op(event["operation"]), Qt.TextElideMode.ElideRight, title_width
        )
        p.drawText(QRectF(50, 4, width - 62, 20), LEFT, title)
        p.setFont(font(11))
        source = modules or {"compiler_generated": "Generated", "unresolved": "Unresolved"}.get(
            event["attribution"], "—"
        )
        phase = {"forward": "FWD", "backward": "BWD"}.get(event["phase"], "—")
        prefix = str(event["step"])
        if self.cycles is not None:
            span = self.cycles[number]
            if span and span.duration is not None:
                prefix = f"{span.duration:,} cyc"
            else:
                prefix = "Incomplete" if span else "No timing"
                accent = AMBER
        text = f"{prefix}  {phase}"
        offset = max(106, 60 + p.fontMetrics().horizontalAdvance(text))
        p.setPen(QColor(accent))
        p.drawText(QRectF(50, 25, offset - 50, 19), LEFT, text)
        p.setPen(QColor(SUB if modules or active else MUTED))
        available = max(0, width - offset - 12)
        p.drawText(
            QRectF(offset, 25, available, 19),
            LEFT,
            p.fontMetrics().elidedText(source, Qt.TextElideMode.ElideRight, available),
        )
        p.setPen(QColor(EDGE))
        p.drawLine(48, self.ROW_HEIGHT - 1, width, self.ROW_HEIGHT - 1)
        p.restore()


class OperationPanel(QWidget):
    activated = Signal()

    def __init__(self):
        super().__init__()
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        self.setMinimumWidth(196)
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
        self.ops.itemClicked.connect(self.activated)
        self.ops.itemActivated.connect(self.activated)
        col.addWidget(self.ops)

    def set_axis(self, cycles):
        self.op_delegate.cycles = cycles
        self.ops.viewport().update()

    def display(self, r, indices):
        filtered = r is not None and len(indices) < len(r.events)
        self.total.setText(f"{len(indices)} / {len(r.events)}" if filtered else "")
        self.total.setVisible(filtered)
        self.op_delegate.step_starts = {
            i
            for pos, i in enumerate(indices)
            if not pos or r.events[i]["step"] != r.events[indices[pos - 1]]["step"]
        }
        with QSignalBlocker(self.ops):
            self.ops.clear()
            for i in indices:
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
