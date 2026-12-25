"""Geometry for directed lanes between physical router tiles."""

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPen, QPolygonF

from .style import BRIGHT, tint


def lane_segments(link, grid):
    """Each wrap hop is drawn as two selectable stubs along opposite grid edges."""
    x, y, pitch = grid
    sign = 1 if link.noc == 0 else -1
    if link.start[1] == link.end[1]:
        direction = QPointF(sign, 0)
    else:
        direction = QPointF(0, sign)
    normal = QPointF(-direction.y(), direction.x())
    offset = normal * min(4.7, pitch * 0.12)

    def center(point):
        return QPointF(x + (point[0] + 0.5) * pitch, y + (point[1] + 0.5) * pitch) + offset

    start, end = center(link.start), center(link.end)
    if link.wraps:
        return [
            (start + direction * pitch * 0.21, start + direction * pitch * 0.63),
            (end - direction * pitch * 0.63, end - direction * pitch * 0.21),
        ]
    return [(start + direction * pitch * 0.21, end - direction * pitch * 0.21)]


def hit_link(geometry, pos, tolerance):
    """Choose the closest lane, reserving each tile centre for core selection."""
    best = None
    for link, segments in geometry.items():
        for a, b in segments:
            if a.x() == b.x():
                distance = abs(pos.x() - a.x())
                inside = min(a.y(), b.y()) <= pos.y() <= max(a.y(), b.y())
            else:
                distance = abs(pos.y() - a.y())
                inside = min(a.x(), b.x()) <= pos.x() <= max(a.x(), b.x())
            if inside and distance < tolerance:
                best, tolerance = link, distance
    return best


def draw_lane(painter, segments, color, width, opacity, progress=None):
    for a, b in segments:
        vector = b - a
        length = vector.manhattanLength()
        if length <= 0:
            continue
        unit = vector / length
        side = QPointF(-unit.y(), unit.x())
        head = min(length * 0.48, width + 3.5)
        tip_base = b - unit * head
        painter.setPen(
            QPen(tint(color, opacity), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap)
        )
        painter.drawLine(a, tip_base + unit)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(tint(color, opacity))
        wing = side * min(head * 0.75, width * 0.65 + 1.6)
        painter.drawPolygon(QPolygonF([b, tip_base + wing, tip_base - wing]))
        if progress is not None:
            painter.setBrush(QColor(BRIGHT))
            painter.drawEllipse(a + vector * progress, 1.8, 1.8)
