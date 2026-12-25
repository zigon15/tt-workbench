"""Three projections of the same source markers, runtime calls and dispatches."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsItem

from .data import DIALECTS, Stage, kernel_document, kernels
from .graph import Diagram
from .style import BG, BORDER, BRIGHT, DIM, EDGE, MUTED, STAGES, SUB, TEXT, font, tint

MODES = {"layered": "Layered graph", "flame": "Flame graph", "timeline": "Execution timeline"}
COMPILER_STAGES = ("FX", "AOTAutograd", "TT-XLA", "StableHLO", "TTIR", "TT-NN IR")
STAGES_ORDER = ("PyTorch", *COMPILER_STAGES, "TT-NN", "Runtime", "TT-Metal", "CPU")


@dataclass
class Block:
    stage: Stage
    key: tuple
    start: int
    indices: list[int] = field(default_factory=list)

    @property
    def end(self):
        return self.start + len(self.indices)


def scoped_indices(run, indices, current, scope):
    if scope == "operation":
        return [current]
    if scope == "model":
        return indices
    focus = run.events[current]
    layers = set(run.modules[current])
    result = []
    for i in indices:
        event = run.events[i]
        if (event["step"], event["phase"]) != (focus["step"], focus["phase"]):
            continue
        if layers or run.modules[i]:
            if not layers.intersection(run.modules[i]):
                continue
        elif event["attribution"] != focus["attribution"]:
            continue
        result.append(i)
    return result


def path_rows(run, indices, current, scope, mode):
    """One column per event. Only merge adjacent cells with the same ancestry."""
    selected = scoped_indices(run, indices, current, scope)
    groups = defaultdict(lambda: defaultdict(list))
    ancestors = {}
    for i in selected:
        event = run.events[i]
        origin = (event["step"], event["phase"], tuple(run.modules[i]), event["attribution"])
        markers = tuple(a["node_id"] for a in run.links[event["id"]])
        groups[origin][markers].append(i)
        ancestors[i] = origin, markers

    # Flame and layered layouts collect a layer's descendants together. The
    # execution view always preserves the order of interleaved dispatches.
    order = selected
    if mode != "timeline":
        order = [i for layer in groups.values() for group in layer.values() for i in group]
    rows = defaultdict(list)

    def add(row, key, stage):
        blocks = rows[row]
        if not blocks or blocks[-1].key != key or blocks[-1].end != column:
            blocks.append(Block(stage, key, column))
        blocks[-1].indices.append(i)

    for column, i in enumerate(order):
        event = run.events[i]
        origin, markers = ancestors[i]
        step, phase, layers, _ = origin
        stages = run.stages(i)
        source = stages[0]
        detail = f"Step {step} · {phase}" + (" · shared" if len(layers) > 1 else "")
        add("PyTorch", origin, Stage(source.name, source.title, detail, source.documents))
        for stage in stages[1:-1] if mode != "timeline" else ():
            name = stage.name
            if name == "TT-NN":
                if i in run.runtime:
                    continue
                name = "TT-NN IR"
            if stage.name in DIALECTS.values():
                names = dict.fromkeys(d.title.partition(" · ")[0] for d in stage.documents)
                stage = Stage(stage.name, " · ".join(names), stage.detail, stage.documents)
            add(name, (origin, markers, stage.title), stage)

        if not run.cpu:
            index = event.get("runtime_index")
            runtime_key = (origin, markers, index if index is not None else event["id"])
            if i in run.runtime:
                add("TT-NN", runtime_key, run.runtime[i])
            else:
                # Static TT-NN sites with the same marker are not proof that
                # any particular site launched this dispatch.
                title = f"Call {index}" if index is not None else "Unresolved"
                add("Runtime", runtime_key, Stage("Runtime", title, "", []))

        execution = stages[-1]
        add(execution.name, (i,), Stage(execution.name, execution.title, execution.detail, []))
        counts = defaultdict(int)
        for kind, kernel in kernels(event):
            doc = kernel_document(kind, kernel)
            title = Path(doc.path).stem or kernel.get("name", "Unknown")
            counts[kind] += 1
            lane = "Compute" if kind == "Compute" else "Data"
            if mode == "flame":
                lane = "Kernels"
            elif counts[kind] > 1:
                lane += f" {counts[kind]}"
            add(lane, (i, kind, counts[kind]), Stage("Kernel", title, kind, [doc]))

    lanes = sorted(rows.keys() - set(STAGES_ORDER))
    return order, {name: rows[name] for name in (*STAGES_ORDER, *lanes) if name in rows}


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
        p.setFont(font(14 if layered else 13, self.active))
        title = stage.title
        if stage.name == "TT-NN":
            title = title.removeprefix("ttnn.")
        if flame and stage.name in ("TT-Metal", "CPU"):
            title = f"{title}   {stage.detail}"
        if flame and stage.name == "Kernel" and self.w < 85:
            title = "C" if stage.detail == "Compute" else "D"
        if flame and stage.name == "PyTorch" and self.w > 185:
            title = f"{title}   ·   {stage.detail}"
        if flame and len(self.block.indices) > 1 and self.w > 190:
            title += f"   ×{len(self.block.indices)}"
        subtitle = stage.detail and self.h >= 45
        align = Qt.AlignmentFlag.AlignCenter
        text = p.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, int(self.w - 10))
        p.drawText(QRectF(4, 0, self.w - 8, self.h - (16 if subtitle else 0)), align, text)
        if subtitle:
            p.setFont(font(11, mono=True))
            p.setPen(QColor(self.color if self.active else SUB))
            detail = p.fontMetrics().elidedText(
                stage.detail, Qt.TextElideMode.ElideRight, int(self.w - 8)
            )
            p.drawText(QRectF(3, self.h - 21, self.w - 6, 17), align, detail)


class OperationPath(Diagram):
    activated = Signal(int, object, bool)

    def __init__(self):
        super().__init__()
        self.mode = "layered"
        self.run = None
        self.scope = None
        self.rows = {}
        self.order = []
        self.labels = []
        self.hidden_stages = set()

    def display(self, run, indices, current, scope, mode):
        if (run, scope, mode) != (self.run, self.scope, self.mode):
            self.automatic = True
        self.run, self.scope, self.mode = run, scope, mode
        self.current = current
        self.highlight = {current}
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
        if self.mode == "layered" and index == self.current and self.order:
            self.highlight = set(members)
            self.draw()

    def connect_blocks(self, parent, child, recorded):
        start = parent.pos() + QPointF(parent.w / 2, parent.h)
        stop = child.pos() + QPointF(child.w / 2, 0)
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
        unit = max(108 if layered else 130, min(255, 640 / count))
        width = unit * count
        focus = (self.order.index(self.current) + 0.5) * unit
        y = 0
        previous = {}
        if timeline:
            self.labels.append(("Order", SUB, 9))
            for pos, i in enumerate(self.order):
                text = self.scene().addSimpleText(f"{i + 1:02}", font(12, True, mono=True))
                text.setBrush(QColor(BRIGHT if i == self.current else MUTED))
                text.setPos((pos + 0.5) * unit - text.boundingRect().width() / 2, y)
            y += 26

        for name, blocks in self.rows.items():
            kernel = blocks[0].stage.name == "Kernel"
            if name in self.hidden_stages or (kernel and "Kernels" in self.hidden_stages):
                continue
            height = 34 if kernel else 48 if layered or timeline else 38
            gap = 10 if layered else 3
            self.labels.append((name, STAGES.get(blocks[0].stage.name, SUB), y + height / 2))
            if timeline:
                self.scene().addLine(0, y + height + 5, width, y + height + 5, QPen(QColor(EDGE)))
            parts = Counter(b.start for b in blocks) if name == "Kernels" else {}
            offsets = Counter()
            for block in blocks:
                span = len(block.indices) * unit
                left = block.start * unit
                if parts:
                    span /= parts[block.start]
                    left += offsets[block.start] * span
                    offsets[block.start] += 1
                w = min(288, span - gap) if layered else span - gap
                item = PathCard(block, w, height, self)
                item.setPos(left + (span - w) / 2, y)
                self.scene().addItem(item)
                if layered:
                    parents = {previous[i] for i in block.indices if i in previous}
                    for parent in parents:
                        recorded = kernel or (
                            name == "TT-Metal" and parent.block.stage.name in ("TT-NN", "Runtime")
                        )
                        self.connect_blocks(parent, item, recorded)
                    # Kernel records are siblings belonging to the dispatch.
                    if not kernel:
                        for i in block.indices:
                            previous[i] = item
            y += height + (21 if layered else 16 if timeline else 2)

        if timeline:
            for pos in range(count + 1):
                self.scene().addLine(pos * unit, 20, pos * unit, y, QPen(QColor(EDGE)))
            self.scene().addRect(
                focus - unit / 2, 0, unit, y, QPen(Qt.PenStyle.NoPen), tint(BRIGHT, 18)
            ).setZValue(-2)
        self.focus_point = QPointF(focus, y / 2)
        self.setSceneRect(-119, -15, width + 132, y + 20)
        if self.automatic:
            self.fit()

    def drawForeground(self, painter, rect):
        # Pin track names to the viewport while panning through a long capture.
        if not self.labels:
            return
        left = max(-119, self.mapToScene(0, 0).x())
        painter.fillRect(QRectF(left, rect.top(), 116, rect.height()), QColor(BG))
        painter.setFont(font(13, True))
        for name, color, y in self.labels:
            painter.setPen(QColor(color))
            painter.drawText(
                QRectF(left, y - 11, 106, 22),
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
        scale = min(
            self.viewport().width() / rect.width(), self.viewport().height() / rect.height()
        )
        scale = min(1.15, max(0.54 if self.mode == "layered" else 0.66, scale))
        self.resetTransform()
        self.scale(scale, scale)
        self.centerOn(self.focus_point or rect.center())
