"""Persistent L1 and DRAM reservoirs, independent of the two traffic fabrics."""

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen, QRadialGradient

from tt_explorer.analysis.operations import size_text
from tt_explorer.ui.rich_text import table
from tt_explorer.ui.style import AMBER, BG, BRIGHT, DIM, ERROR, SUB, TEAL, font, tint

from .liquid import CORE_RADIUS, drop, radius_for_bytes

DRAM_RADIUS = 0.8


def percent(value):
    if value is None:
        return "—"
    if 0 < value < 0.01:
        return f"{value:.2g}%"
    return f"{value:.2f}".rstrip("0").rstrip(".") + "%"


def summary(snapshot):
    if not snapshot.located:
        return snapshot.warning or "Bank placement unavailable"
    core, bank = snapshot.fullest
    return f"Highest {snapshot.source} · L1 {percent(core)} · DRAM {percent(bank)}"


def tooltip(snapshot, chip, point):
    item = snapshot.at(chip, point)
    if item is None:
        return "Memory unavailable"
    return f"{snapshot.source.title()}: {size_text(item.used)} / {size_text(item.capacity)} · {percent(item.percent)}"


def memory_html(snapshot, chip, point=None):
    if not chip:
        return ""
    if not snapshot.located:
        return f"<p>{summary(snapshot)}. Per-bank memory requires a memory-occupancy capture.</p>"
    workers = sum(kind == "Tensix" for kind in chip.tiles.values())
    html = (
        "<h4>MEMORY AT DISPATCH</h4>"
        f"{summary(snapshot)}<br>{len(snapshot.cores)}/{workers} cores · "
        f"{len(snapshot.channels)}/{len(chip.channels)} channels<br>"
    )
    if point is not None and chip.tiles.get(point) in ("Tensix", "DRAM"):
        item = snapshot.at(chip, point)
        if item is None:
            return html + "<p>Selected bank unavailable.</p>"
        rows = [
            ("Tracked", f"{item.used:,} B · {percent(item.percent)}"),
            ("Physical capacity", size_text(item.capacity)),
            ("Allocator", size_text(item.allocated)),
        ]
        if item.circular is not None:
            rows.extend(
                [
                    ("Local circular buffers", size_text(item.circular)),
                    ("Dataflow / scratch", size_text(item.dataflow)),
                ]
            )
        return html + table(rows)
    return html


def gutters(chip, grid):
    """One reservoir per physical channel. Every port on the chip maps to the same sample."""
    x, y, pitch = grid
    split = (len(chip.channels) + 1) // 2
    for bank, ports in enumerate(chip.channels):
        if not ports:
            continue
        right = bank >= split
        count = len(chip.channels) - split if right else split
        col = chip.width + 1.34 if right else -1.34
        row = (bank % split + 0.5) * chip.height / count
        # Leave the grid's coordinate labels between the left reservoirs and D0–D3.
        yield bank, ports[0], QPointF(x + col * pitch + (19 if right else -19), y + row * pitch)


def reservoir(p, center, r, usage, color, *, boundary=False):
    rect = QRectF(center.x() - r, center.y() - r, 2 * r, 2 * r)
    pct = usage.percent if usage else None
    if pct is None:
        p.setPen(QPen(tint(AMBER, 175) if color == AMBER else QColor(DIM), 1, Qt.PenStyle.DashLine))
        p.setBrush(tint(AMBER, 20) if color == AMBER else Qt.BrushStyle.NoBrush)
        p.drawEllipse(rect)
        return
    ratio = min(1, pct / 100)
    if pct >= 90:
        color = ERROR
    p.setPen(QPen(tint(color, 100 if boundary else 158), 1))
    p.setBrush(tint(AMBER, 20) if color == AMBER else tint(BG, 212))
    p.drawEllipse(rect)
    if ratio and boundary:
        # Keep the centre clear until data is observed, even at high area gain.
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(color), 1.5))
        p.drawArc(rect, 90 * 16, -round(360 * 16 * ratio))
    elif ratio:
        radius = r * math.sqrt(ratio)
        fill = QRadialGradient(center, radius, center - QPointF(radius * 0.22, radius * 0.28))
        fill.setColorAt(0, tint(BRIGHT, round(125 + 130 * ratio)))
        fill.setColorAt(0.38, tint(color, round(156 + 99 * ratio)))
        fill.setColorAt(0.76, tint(color, 200))
        fill.setColorAt(1, tint(color, 125))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fill)
        p.drawEllipse(center, radius, radius)
        p.setPen(QPen(QColor(color), max(1.2, r * 0.14)))
        p.drawArc(rect, 90 * 16, -round(360 * 16 * ratio))


def paint_memory(p, grid, chip, snapshot, selected, *, boundary=False, levels=None):
    x, y, pitch = grid
    p.save()
    for (col, row), kind in chip.tiles.items():
        if snapshot and kind == "Tensix":
            center = QPointF(x + (col + 0.5) * pitch, y + (row + 0.5) * pitch)
            reservoir(
                p,
                center,
                pitch * CORE_RADIUS,
                snapshot.cores.get((col, row)),
                TEAL,
                boundary=boundary,
            )
    p.setFont(font(max(9, min(13, int(pitch * 0.37))), True))
    for bank, _, center in gutters(chip, grid):
        item = snapshot.channels.get(bank) if snapshot else None
        reservoir(p, center, pitch * DRAM_RADIUS, item, AMBER, boundary=boundary)
        p.setPen(QColor(BRIGHT if chip.bank.get(selected) == bank else SUB))
        text = f"GDDR {bank}"
        label = QRectF(center.x() - pitch, center.y() - 1.42 * pitch, 2 * pitch, 0.6 * pitch)
        if p.fontMetrics().horizontalAdvance(text) > label.width():
            text = f"D{bank}"
        p.drawText(label, Qt.AlignmentFlag.AlignCenter, text)
        if pitch >= 21:
            value = percent(item.percent) if item else "—"
            if levels is not None and bank in levels:
                change = levels[bank]
                value = ("~" if change.estimated else "") + size_text(change.resident)
            if p.fontMetrics().horizontalAdvance(value) <= label.width() + 6:
                p.drawText(label.translated(0, 2.24 * pitch), Qt.AlignmentFlag.AlignCenter, value)
    p.restore()


def paint_resident(p, grid, chip, levels, fluid):
    x, y, pitch = grid
    p.save()
    for key, change in levels.items():
        if isinstance(key, tuple):
            center = QPointF(x + (key[0] + 0.5) * pitch, y + (key[1] + 0.5) * pitch)
            radius = radius_for_bytes(change.resident, chip.l1, pitch * CORE_RADIUS, fluid.l1_gain)
            drop(p, center, radius, TEAL)
    for channel, _, center in gutters(chip, grid):
        if channel not in levels:
            continue
        size = levels[channel].resident
        r = radius_for_bytes(size, chip.dram, pitch * DRAM_RADIUS, fluid.dram_gain or 1)
        drop(p, center, r, AMBER)
    p.restore()
