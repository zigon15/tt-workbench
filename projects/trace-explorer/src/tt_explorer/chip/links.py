"""Geometry for directed lanes between physical router tiles."""

import math

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainterPath, QPen, QPolygonF

from tt_explorer.ui.style import BRIGHT, tint


def junction(point, noc, grid):
    """Horizontal and vertical lanes of one fabric meet at a common corner."""
    x, y, pitch = grid
    offset = min(4.7, pitch * 0.12) * (1 if noc == 0 else -1)
    return QPointF(x + (point[0] + 0.5) * pitch - offset, y + (point[1] + 0.5) * pitch + offset)


def lane_segments(link, grid, *, continuous=False):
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
    a = junction(link.start, link.noc, grid) if continuous else start + direction * pitch * 0.21
    b = junction(link.end, link.noc, grid) if continuous else end - direction * pitch * 0.21
    if link.wraps:
        return [
            (a, start + direction * pitch * 0.63),
            (end - direction * pitch * 0.63, b),
        ]
    return [(a, b)]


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


def pulse_position(segments, fraction):
    """Advance across both wrap stubs without drawing across the chip."""
    if len(segments) == 2:
        (a, b), (c, d) = segments
        length = (b - a).manhattanLength()
        split = length / (length + (d - c).manhattanLength())
        if fraction < split:
            return a + (b - a) * (fraction / split)
        return c + (d - c) * ((fraction - split) / (1 - split))
    a, b = segments[0]
    return a + (b - a) * fraction


def endpoint_curve(edge, grid, paired):
    source, target, noc = edge
    start, stop = (junction(point, noc, grid) for point in (source, target))
    vector = stop - start
    length = math.hypot(vector.x(), vector.y())
    normal = QPointF(-vector.y(), vector.x()) / length
    bend = min(length * 0.23, grid[2] * 1.5)
    mid = (start + stop) / 2 + normal * bend * (-1 if paired and noc else 1)
    curve = QPainterPath(start)
    curve.quadTo(mid, stop)
    return curve


def draw_lane(painter, segments, color, width, opacity):
    painter.setPen(
        QPen(tint(color, opacity), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    )
    for a, b in segments:
        painter.drawLine(a, b)


def draw_head(painter, a, b, pitch, color, *, compact=False):
    vector = b - a
    length = math.hypot(vector.x(), vector.y())
    if not length:
        return
    unit = vector / length
    size = min(12, pitch * 0.32, length * 0.65)
    if compact:
        size *= 0.58
    tip = b - unit * min(9, pitch * 0.14)
    base = tip - unit * size
    wing = QPointF(-unit.y(), unit.x()) * size * 0.63
    painter.setPen(Qt.PenStyle.NoPen if compact else QPen(QColor(BRIGHT), 1))
    painter.setBrush(tint(color, 175 if compact else 255))
    painter.drawPolygon(QPolygonF([tip, base + wing, base - wing]))
