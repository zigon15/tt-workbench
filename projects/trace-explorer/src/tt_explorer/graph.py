"""Zoomable compilation paths and data dependencies, drawn entirely with Qt."""

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsView

from .data import DIALECTS, Document, Stage, kernel_document, kernels, short_op
from .style import (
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


@dataclass
class Vertex:
    key: str
    stage: Stage
    parents: list[str]
    markers: list[str]


def dependency_graph(run, file):
    """Use recorded FX inputs or MLIR SSA operands within each function."""
    vertices = []
    if file.endswith(".json"):
        graph = Path(file).stem
        stage_name = {"fx": "FX", "tt": "TT-XLA"}.get(graph.partition("_")[0], "AOTAutograd")
        for node in run.nodes.values():
            if node["id"].partition(":")[0] != graph:
                continue
            title = short_op(node["target"])
            stage = run.node_stage(stage_name, [node])
            if node["op"] in ("placeholder", "output"):
                stage.title = "Input" if node["op"] == "placeholder" else "Output"
                stage.detail = node["name"]
            else:
                stage.title = node.get("module") or title
                stage.detail = title if node.get("module") else node["name"]
            vertices.append(Vertex(node["id"], stage, node["inputs"], [node["id"]]))
        return vertices
    sites = {op["line"]: op for op in run.ir if op["file"] == file}
    definitions = {}
    for line, text in enumerate(Document("", file).read(run.path).splitlines(), 1):
        if "func.func " in text:
            definitions.clear()
        if line not in sites or "=" not in text:
            continue
        site = sites[line]
        lhs, rhs = text.split("=", 1)
        operands = re.findall(r"%[\w.$-]+", rhs.partition("<{")[0])
        parents = list(dict.fromkeys(definitions[x] for x in operands if x in definitions))
        key = f"L{line}"
        for value in re.findall(r"%[\w.$-]+", lhs):
            definitions[value] = key
        title = site["operation"]
        doc = Document(f"{title} · line {line}", file, line)
        dialect = title.partition(".")[0]
        stage = Stage(DIALECTS.get(dialect, dialect), title, lhs.strip() + f"   ·   L{line}", [doc])
        vertices.append(Vertex(key, stage, parents, site["nodes"]))
    return vertices


class Card(QGraphicsItem):
    def __init__(self, stage, width, action, compact=False, active=False):
        super().__init__()
        self.stage, self.w, self.action = stage, width, action
        self.compact, self.active = compact, active
        self.h = 53 if compact else 44
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"{stage.name}  {stage.title}\n{stage.detail}\nClick to inspect")

    def boundingRect(self):
        return QRectF(-1, -1, self.w + 2, self.h + 2)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.action()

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

        if self.compact:
            label(
                14,
                5,
                self.w - 24,
                22,
                self.stage.title,
                BRIGHT if hot else accent if self.stage.name == "Kernel" else TEXT,
                font(14, True),
            )
            label(14, 27, self.w - 24, 19, self.stage.detail, SUB, font(11, mono=True))
        else:
            label(16, 0, 100, self.h, self.stage.name, accent, font(13, True))
            tail = min(self.w * 0.26, 114)
            label(122, 0, self.w - 143 - tail, self.h, self.stage.title, TEXT, font(13, True, True))
            label(
                self.w - tail - 14,
                0,
                tail,
                self.h,
                self.stage.detail,
                SUB,
                font(11, mono=True),
                Qt.AlignmentFlag.AlignRight,
            )


class Diagram(QGraphicsView):
    inspect = Signal(object)
    jump = Signal(object)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.automatic = True
        self.path_view = False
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
        if 0.2 <= self.transform().m11() * factor <= 3:
            self.scale(factor, factor)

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
            ratio = max(0.8 if self.path_view else 0.57, ratio)
        ratio = min(1.22 if self.path_view else 1.0, ratio)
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
        self.fit()

    def connect_cards(self, parent, child):
        start = parent.pos() + QPointF(parent.w / 2, parent.h)
        stop = child.pos() + QPointF(child.w / 2, 0)
        center = (stop.y() + start.y()) / 2
        path = QPainterPath(start)
        path.cubicTo(start.x(), center, stop.x(), center, stop.x(), stop.y() - 4)
        color = QColor(MUTED if self.path_view or child.active or parent.active else DIM)
        self.scene().addPath(path, QPen(color, 1.55)).setZValue(-2)
        tip = QPolygonF([stop, stop - QPointF(4, 6), stop - QPointF(-4, 6)])
        self.scene().addPolygon(tip, QPen(Qt.PenStyle.NoPen), color).setZValue(-1)

    def path(self, stages, event):
        self.clear()
        self.path_view = True
        prev = None
        for i, stage in enumerate(stages):
            item = Card(
                stage,
                466,
                lambda s=stage: self.inspect.emit(s),
                active=i == len(stages) - 1,
            )
            item.setPos(0, i * 61)
            self.scene().addItem(item)
            if prev:
                self.connect_cards(prev, item)
            prev = item
        groups = defaultdict(list)
        for kind, kernel in kernels(event):
            groups[kind].append(kernel)
        for idx, (kind, group) in enumerate(groups.items()):
            docs = [kernel_document(kind, kernel) for kernel in group]
            width = 466 if len(groups) == 1 else 224
            stage = Stage("Kernel", f"{kind}   ·   {len(group)}", Path(docs[0].path).name, docs)
            item = Card(stage, width, lambda s=stage: self.inspect.emit(s), compact=True)
            item.setPos(idx * 242, len(stages) * 61 + 6)
            self.scene().addItem(item)
            self.connect_cards(prev, item)
        self.finish()

    def dependencies(self, vertices, selected):
        self.path_view = False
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
                    compact=True,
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
