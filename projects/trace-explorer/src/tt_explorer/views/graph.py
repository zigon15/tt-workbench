"""Zoomable compilation paths and data dependencies, drawn entirely with Qt."""

from collections import defaultdict

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsView

from tt_explorer.ui.style import (
    BG,
    BORDER,
    BRIGHT,
    CONTROL,
    DIM,
    EDGE,
    HOVER,
    MUTED,
    SELECTED,
    STAGES,
    SUB,
    TEXT,
    font,
)


class Card(QGraphicsItem):
    def __init__(self, stage, width, action, active=False):
        super().__init__()
        self.stage, self.w, self.action = stage, width, action
        self.active = active
        self.h = 53
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"{stage.name}  {stage.title}\n{stage.detail}")

    def boundingRect(self):
        return QRectF(-1, -1, self.w + 2, self.h + 2)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            QTimer.singleShot(0, self.action)

    def paint(self, p, option, widget=None):
        hot = self.isUnderMouse() or self.active
        accent = STAGES.get(self.stage.name, SUB)
        outline = TEXT if self.active else MUTED if hot else BORDER
        p.setPen(QPen(QColor(outline), 1.3 if self.active else 1))
        p.setBrush(QColor(SELECTED if self.active else HOVER if hot else CONTROL))
        rect = QRectF(0, 0, self.w, self.h)
        p.drawRoundedRect(rect, 6, 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(accent))
        p.drawRoundedRect(QRectF(0, 10, 3, self.h - 20), 1.5, 1.5)

        def label(x, y, width, height, text, color, f, align=Qt.AlignmentFlag.AlignLeft):
            p.setFont(f)
            p.setPen(QColor(color))
            elided = p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(width))
            p.drawText(QRectF(x, y, width, height), align | Qt.AlignmentFlag.AlignVCenter, elided)

        label(14, 5, self.w - 24, 22, self.stage.title, BRIGHT if hot else TEXT, font(14, True))
        label(14, 27, self.w - 24, 19, self.stage.detail, SUB, font(11, mono=True))


class Diagram(QGraphicsView):
    jump = Signal(object)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.automatic = True
        self.focus_point = None

    def drawBackground(self, painter, rect):
        painter.fillRect(rect, QColor(BG))
        if self.transform().m11() < 0.45:
            return
        painter.setPen(QPen(QColor(EDGE), 1.25))
        painter.drawPoints(
            [
                QPointF(x, y)
                for x in range(int(rect.left()) // 20 * 20, int(rect.right()), 20)
                for y in range(int(rect.top()) // 20 * 20, int(rect.bottom()), 20)
            ]
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.automatic:
            self.fit()

    def zoom(self, factor):
        self.automatic = False
        if 0.02 <= self.transform().m11() * factor <= 3:
            self.scale(factor, factor)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.automatic = False
        super().mouseMoveEvent(event)

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom(1.15 if event.angleDelta().y() > 0 else 1 / 1.15)
        else:
            super().wheelEvent(event)

    def fit(self, full=False):
        self.automatic = True
        rect = self.sceneRect()
        if rect.isEmpty():
            return
        ratio = min(
            self.viewport().width() / rect.width(), self.viewport().height() / rect.height()
        )
        if not full:
            ratio = max(0.57, ratio)
        ratio = min(1.0, ratio)
        self.resetTransform()
        self.scale(ratio, ratio)
        self.centerOn(rect.center() if full else self.focus_point or rect.center())

    def clear(self, message=""):
        self.scene().clear()
        self.focus_point = None
        if message:
            item = self.scene().addText(message, font(14))
            item.setDefaultTextColor(QColor(MUTED))
            self.finish()

    def finish(self):
        self.setSceneRect(self.scene().itemsBoundingRect().adjusted(-24, -20, 24, 20))
        if self.automatic:
            self.fit()

    def connect_cards(self, parent, child):
        start = parent.pos() + QPointF(parent.w / 2, parent.h)
        stop = child.pos() + QPointF(child.w / 2, 0)
        center = (stop.y() + start.y()) / 2
        path = QPainterPath(start)
        path.cubicTo(start.x(), center, stop.x(), center, stop.x(), stop.y() - 4)
        color = QColor(MUTED if child.active or parent.active else DIM)
        self.scene().addPath(path, QPen(color, 1.55)).setZValue(-2)
        tip = QPolygonF([stop, stop - QPointF(4, 6), stop - QPointF(-4, 6)])
        self.scene().addPolygon(tip, QPen(Qt.PenStyle.NoPen), color).setZValue(-1)

    def dependencies(self, vertices, selected):
        if not vertices:
            self.clear("No recorded graph for this stage")
            return
        self.clear()
        depths, layers, items = {}, defaultdict(list), {}
        for vertex in vertices:
            depth = max((depths.get(key, -1) for key in vertex.parents), default=-1) + 1
            depths[vertex.key] = depth
            layers[depth].append(vertex)
        for depth, layer in layers.items():
            for i, vertex in enumerate(layer):
                active = bool(selected.intersection(vertex.markers))
                item = Card(
                    vertex.stage,
                    202,
                    lambda v=vertex: self.jump.emit(v),
                    active=active,
                )
                item.setPos((i - (len(layer) - 1) / 2) * 228, depth * 91)
                self.scene().addItem(item)
                items[vertex.key] = item
                if active and self.focus_point is None:
                    self.focus_point = item.sceneBoundingRect().center()
        for vertex in vertices:
            for parent in vertex.parents:
                if parent in items:
                    self.connect_cards(items[parent], items[vertex.key])
        self.finish()
