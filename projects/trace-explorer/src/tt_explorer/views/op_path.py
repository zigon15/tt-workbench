"""Interactive model-to-kernel diagrams."""

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainterPath, QPen, QTransform
from PySide6.QtWidgets import QGraphicsItem, QGraphicsView

from tt_explorer.analysis.path_data import path_rows, spans
from tt_explorer.ui.style import BG, BORDER, BRIGHT, DIM, EDGE, MUTED, STAGES, SUB, TEXT, font, tint
from tt_explorer.views.graph import Diagram

GUTTER = 156
HEADERS = ("Model", "Pass")
BRANCHES = (*HEADERS, "PyTorch", "Origin")


class PathCard(QGraphicsItem):
    def __init__(self, block, width, height, view):
        super().__init__()
        self.block = block
        self.w, self.h = width, height
        self.mode = view.mode
        self.active = not view.highlight.isdisjoint(block.indices)
        self.current = view.current in block.indices
        self.action = view.activate
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        stage = block.stage
        self.color = STAGES.get(stage.name, SUB)
        count = len(block.indices)
        suffix = f"\n{count} calls" if count > 1 else ""
        self.setToolTip(f"{stage.name} · {stage.title}\n{stage.detail}{suffix}".strip())

    def boundingRect(self):
        return QRectF(-1, -1, self.w + 2, self.h + 2)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        # The selection may replace this scene, so dispatch after the mouse event.
        action, block = self.action, self.block
        fraction = max(0, min(0.999999, event.pos().x() / self.w))
        QTimer.singleShot(0, lambda: action(block, fraction))

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.block.stage.documents:
            action, block = self.action, self.block
            QTimer.singleShot(0, lambda: action(block, 0, inspect=True))

    def paint(self, p, option, widget=None):
        stage = self.block.stage
        hot = self.isUnderMouse()
        layered = self.mode == "layered"
        flame = self.mode == "flame"
        selected = self.current and stage.name in ("TT-Metal", "CPU")
        outline = BRIGHT if selected or hot else self.color if self.active else BORDER
        p.setPen(QPen(QColor(outline), 1.8 if selected else 1))
        alpha = (116 if flame else 54) if self.active or hot else (68 if flame else 19)
        p.setBrush(QColor(BG))
        radius = 6 if layered else 2
        rect = QRectF(0, 0, self.w, self.h)
        p.drawRoundedRect(rect, radius, radius)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(tint(self.color, alpha))
        p.drawRoundedRect(rect, radius, radius)
        p.setPen(QColor(BRIGHT if self.active or hot else TEXT))
        # At overview scale prioritise legible names over secondary details.
        scale = p.worldTransform().m11()
        size = max(14 if layered else 13, min(24, round(10 / scale)))
        p.setFont(font(size, self.active or stage.name in HEADERS))
        if len(self.block.indices) > 1:
            # Long branches can be wider than the viewport. Centre their
            # titles in the part still visible beside the pinned row labels.
            view = self.scene().views()[0]
            visible = view.mapToScene(view.viewport().rect()).boundingRect()
            visible.setLeft(max(-GUTTER, visible.left()) + GUTTER)
            visible = self.mapRectFromScene(visible)
            rect.setLeft(max(rect.left(), visible.left()))
            rect.setRight(min(rect.right(), visible.right()))
            if rect.width() <= 10:
                return
        title = stage.title
        if stage.name == "TT-NN":
            title = title.removeprefix("ttnn.")
        if flame and stage.name in ("TT-Metal", "CPU"):
            title = f"{title}   {stage.detail}"
        if flame and stage.name == "Kernel" and self.w < 85:
            title = "C" if stage.detail == "Compute" else "D"
        if (flame or stage.name in BRANCHES) and len(self.block.indices) > 1:
            title += f"   ×{len(self.block.indices)}"
        subtitle = stage.detail and self.h >= 45 and scale >= 0.68
        align = Qt.AlignmentFlag.AlignCenter
        text = p.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, int(rect.width() - 8))
        p.drawText(rect.adjusted(4, 0, -4, -16 if subtitle else 0), align, text)
        if subtitle:
            p.setFont(font(11, mono=True))
            p.setPen(QColor(self.color if self.active else SUB))
            detail = p.fontMetrics().elidedText(
                stage.detail, Qt.TextElideMode.ElideRight, int(rect.width() - 8)
            )
            p.drawText(QRectF(rect.left() + 3, self.h - 21, rect.width() - 6, 17), align, detail)


class OperationPath(Diagram):
    activated = Signal(int, object, bool)

    def __init__(self):
        super().__init__()
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.mode = "layered"
        self.run = None
        self.scope = None
        self.indices = None
        self.rows = {}
        self.order = []
        self.labels = []
        self.hidden_stages = set()

    def display(self, run, indices, current, scope, mode):
        changed = (run, scope, mode) != (self.run, self.scope, self.mode)
        if changed:
            self.automatic = True
        self.run, self.scope, self.mode = run, scope, mode
        self.current = current
        self.highlight = {current}
        if changed or scope != "model" or not self.rows or self.indices != indices:
            self.indices = indices
            self.order, self.rows = path_rows(run, indices, current, scope, mode)
        self.draw()

    def set_stage(self, name, visible):
        if visible:
            self.hidden_stages.discard(name)
        else:
            self.hidden_stages.add(name)
        if self.order:
            self.draw()

    def activate(self, block, fraction, inspect=False):
        members = block.indices
        if self.mode == "layered" or inspect:
            index = self.current if self.current in members else members[0]
        else:
            index = members[int(len(members) * fraction)]
        self.activated.emit(index, block.stage, inspect or block.stage.name == "Kernel")
        if self.mode == "timeline" and block.stage.name in ("PyTorch", "Origin"):
            # The timeline can split a layer across non-adjacent columns.
            highlight = {i for b in self.rows["PyTorch"] if b.key == block.key for i in b.indices}
        elif self.mode == "layered" or block.stage.name in BRANCHES:
            highlight = set(members)
        else:
            highlight = {index}
        if index == self.current and self.order and self.highlight != highlight:
            self.highlight = highlight
            self.draw()

    def connect_blocks(self, parent, child, recorded):
        start = parent.pos() + QPointF(parent.w / 2, parent.h)
        stop = child.pos() + QPointF(child.w / 2, 0)
        if parent.block.stage.name in HEADERS:
            start.setX(stop.x())
        mid = (start.y() + stop.y()) / 2
        path = QPainterPath(start)
        if child.block.stage.name == "Kernel":
            # Route beside sibling kernels, never through their labels.
            edge = child.x() - 4
            path.lineTo(start.x(), start.y() + 7)
            path.lineTo(edge, start.y() + 7)
            path.lineTo(edge, child.y() + child.h / 2)
            path.lineTo(child.x(), child.y() + child.h / 2)
        else:
            path.cubicTo(start.x(), mid, stop.x(), mid, stop.x(), stop.y())
        active = child.active and parent.active
        pen = QPen(QColor(child.color if active else DIM), 2 if active else 1.3)
        if not recorded:
            pen.setStyle(Qt.PenStyle.DashLine)
        self.scene().addPath(path, pen).setZValue(-1)

    def clear(self, message=""):
        self.run = self.indices = None
        self.labels = []
        self.order = []
        self.rows = {}
        super().clear(message)

    def draw(self):
        super().clear()
        self.labels = []
        layered = self.mode == "layered"
        timeline = self.mode == "timeline"
        count = len(self.order)
        unit = max(108 if layered or self.scope == "model" else 130, min(255, 640 / count))
        width = unit * count
        focus = (self.order.index(self.current) + 0.5) * unit
        y = 0
        previous = {}
        if timeline:
            self.labels.append(("Order", SUB, 14))
            for pos, i in enumerate(self.order):
                text = self.scene().addSimpleText(f"{i + 1:02}", font(20, True, mono=True))
                text.setBrush(QColor(BRIGHT if i == self.current else MUTED))
                text.setPos((pos + 0.5) * unit - text.boundingRect().width() / 2, y)
            y += 34

        for name, blocks in self.rows.items():
            kernel = blocks[0].stage.name == "Kernel"
            if name in self.hidden_stages or (kernel and "Kernels" in self.hidden_stages):
                continue
            height = 34 if kernel else 48 if layered or timeline else 38
            gap = 10 if layered else 3
            color = STAGES.get(name, STAGES.get(blocks[0].stage.name, SUB))
            self.labels.append((name, color, y + height / 2))
            if timeline:
                self.scene().addLine(0, y + height + 5, width, y + height + 5, QPen(QColor(EDGE)))
            for block, start, calls in spans(name, blocks):
                span = calls * unit
                left = start * unit
                w = span - gap
                if layered and name not in HEADERS:
                    # Leave space around parent cards, but keep them within
                    # reach of the outermost children on very wide branches.
                    w = min(w, max(288, span - 2 * unit))
                item = PathCard(block, w, height, self)
                item.setPos(left + (span - w) / 2, y)
                self.scene().addItem(item)
                if layered:
                    parents = {previous[i] for i in block.indices if i in previous}
                    for parent in parents:
                        parent_name = parent.block.stage.name
                        recorded = (
                            kernel
                            or parent_name in HEADERS
                            or (name == "TT-Metal" and parent_name in ("TT-NN", "Runtime"))
                        )
                        self.connect_blocks(parent, item, recorded)
                    # Kernel records are siblings belonging to the dispatch.
                    if not kernel:
                        for i in block.indices:
                            previous[i] = item
            y += height + (21 if layered else 16 if timeline else 2)

        if timeline:
            for pos in range(count + 1):
                self.scene().addLine(pos * unit, 30, pos * unit, y, QPen(QColor(EDGE)))
            self.scene().addRect(
                focus - unit / 2, 0, unit, y, QPen(Qt.PenStyle.NoPen), tint(BRIGHT, 18)
            ).setZValue(-2)
        self.unit = unit
        self.focus_point = QPointF(focus, y / 2)
        self.setSceneRect(-GUTTER, -15, width + GUTTER + 13, y + 20)
        if self.automatic:
            self.fit()

    def drawForeground(self, painter, rect):
        # Pin track names to the viewport while panning through a long capture.
        if not self.labels:
            return
        left = max(-GUTTER, self.mapToScene(0, 0).x())
        painter.fillRect(QRectF(left, rect.top(), GUTTER - 3, rect.height()), QColor(BG))
        painter.setFont(font(max(13, min(21, round(9 / self.transform().m11()))), True))
        for name, color, y in self.labels:
            painter.setPen(QColor(color))
            painter.drawText(
                QRectF(left, y - 16, GUTTER - 13, 32),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                name,
            )

    def fit(self, full=False):
        if full or not self.order:
            super().fit(full)
            return
        rect = self.sceneRect()
        if rect.isEmpty():
            return
        self.automatic = True
        # Frame the current pass, keeping nearby layers visible even when the
        # whole trace spans many screens. Large passes follow the selected call.
        branch = next(b for b in self.rows["Pass"] if self.current in b.indices)
        span = len(branch.indices) * self.unit
        width = min(span, 10 * self.unit) if self.scope == "model" else span
        # Use stable bounds. Fitting to the current viewport can alternately
        # add and remove a scrollbar, recursively triggering another fit.
        bounds = self.maximumViewportSize()
        scale = min(
            (bounds.width() - self.verticalScrollBar().sizeHint().width()) / (width + GUTTER + 13),
            (bounds.height() - self.horizontalScrollBar().sizeHint().height()) / rect.height(),
        )
        scale = min(1.15, max(0.37 if self.scope == "model" else 0.54, scale))
        self.setTransform(QTransform.fromScale(scale, scale))
        half = (self.viewport().width() / scale - GUTTER) / 2
        start = branch.start * self.unit
        x = (
            start + span / 2
            if span <= 2 * half
            else min(max(self.focus_point.x(), start + half), start + span - half)
        )
        y = min(rect.center().y(), rect.top() + self.viewport().height() / (2 * scale))
        self.centerOn(x - GUTTER / 2, y)
