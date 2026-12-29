"""Cycle-addressable liquid illustration of TT-NPE routes, painted with Qt's raster engine."""

import math
from dataclasses import dataclass
from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QRadialGradient, qRgba

from tt_explorer.ui.style import NOC_HEAT, TEAL
from tt_trace.traffic import DEFAULT_CAPACITY

from .heatmap import color_table
from .links import junction, lane_segments, pulse_position

# Physical tiles have a 0.16-pitch inset on each side. Leave a thin gap to the border.
CORE_RADIUS = 0.33
# Reserve half a hop for the final movement from router to memory.
LANDING = 0.5


@dataclass(frozen=True)
class Fluid:
    l1_gain: float = 1  # physical capacity / peak resident bytes in Auto
    dram_gain: int = 0  # Auto: one labelled display scale for the whole selection
    thickness: int = 100
    viscosity: int = 55
    glow: int = 65
    persistence: int = 90  # simulated cycles


@lru_cache(maxsize=128)
def stamp(radius):
    """A compact smooth kernel; additive overlap forms a neck between nearby drops."""
    side = radius * 2
    image = QImage(side, side, QImage.Format.Format_RGB32)
    gradient = QRadialGradient(QPointF(radius, radius), radius)
    for i in range(17):
        v = round(150 * (1 - (i / 16) ** 2) ** 3)
        gradient.setColorAt(i / 16, QColor(v, v, v))
    p = QPainter(image)
    p.fillRect(image.rect(), gradient)
    p.end()
    return image


@lru_cache(maxsize=32)
def palette(noc, glow):
    color = QColor(NOC_HEAT[noc])
    entries = []
    for i in range(256):
        # Translucent halo, narrow bright contour, saturated body and a white specular core.
        surface = min(1, max(0, (i - 48) / 24))
        halo = glow / 100 * min(1, i / 52) ** 0.85
        alpha = round(255 * (0.58 * halo * (1 - surface) + 0.97 * surface))
        shine = 0.42 * math.exp(-(((i - 77) / 14) ** 2)) + 0.86 * (i / 255) ** 3
        rgb = (round(c + (255 - c) * shine) for c in color.getRgb()[:3])
        entries.append(qRgba(*rgb, alpha))
    return entries


@lru_cache(maxsize=8192)
def geometry(hop, pitch):
    return lane_segments(hop, (pitch, pitch, pitch), continuous=True)


@lru_cache(maxsize=65536)
def pixel(hop, pitch, fraction):
    point = pulse_position(geometry(hop, pitch), fraction)
    return round(point.x()), round(point.y())


@lru_cache(maxsize=128)
def wake_strip(pitch, radius, vertical):
    """Cache repeated full-hop trails. Wrap stubs and incomplete hops use individual stamps."""
    size = 2 * radius
    side = size + pitch
    strip = QImage(
        size if vertical else side, side if vertical else size, QImage.Format.Format_RGB32
    )
    strip.fill(0xFF000000)
    p = QPainter(strip)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
    for j in range(10):
        pos = round(j * pitch / 9)
        p.drawImage(0 if vertical else pos, pos if vertical else 0, stamp(radius))
    p.end()
    return strip


def recent(dispatch, cycle, persistence):
    """Reconstruct the same finite history after play, seek, or a speed change."""
    seen = set()
    first = max(0, int(cycle - persistence) // dispatch.width)
    for i in range(int(cycle) // dispatch.width, first - 1, -1):
        for packet in dispatch.active(i):
            if packet.id not in seen and packet.start <= cycle < packet.end + persistence:
                seen.add(packet.id)
                yield packet


def field(dispatch, cycle, fluid, pitch):
    """Only the wake decays. Neither payload size nor stored data depends on this texture."""
    chip = dispatch.chip
    width, height = (chip.width + 2) * pitch, (chip.height + 2) * pitch
    scale = fluid.thickness / 100
    stretch = fluid.viscosity / 100
    # Coalesce coincident traffic before painting. Preserve demand on shared trunks.
    streams = {}
    tail = fluid.persistence
    for packet in recent(dispatch, cycle, tail):
        duration = packet.end - packet.start
        t = min(1.0, (cycle - packet.start) / duration)
        depth = len(packet.levels) + LANDING
        head = depth * t
        if not packet.levels or not tail:
            continue
        for level, hops in enumerate(packet.levels):
            if level > head:
                break
            extent = min(1, head - level)
            departed = packet.start + duration * (level + extent) / depth
            age = max(0, cycle - departed)
            if age >= tail:
                continue
            sample = min(packet.end - 1, int(departed)) // dispatch.width
            rates, _ = dispatch.samples(sample)
            for hop in hops:
                weight = min(1, rates.get(hop, 0) / DEFAULT_CAPACITY) ** 0.5
                # The wake decays in simulated time. It never joins the two
                # stubs of a torus wrap through the middle of the chip.
                wake = weight * (1 - age / tail) ** (1.6 - stretch)
                if wake:
                    previous = streams.get(hop, (0, 0))
                    streams[hop] = max(previous[0], extent), max(previous[1], wake)
    for noc in {hop.noc for hop in streams}:
        density = QImage(width, height, QImage.Format.Format_RGB32)
        density.fill(0xFF000000)
        p = QPainter(density)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)

        for hop, (extent, wake) in streams.items():
            if hop.noc == noc:
                p.setOpacity(0.34 * wake)
                pixels = max(1, round(scale * (0.08 + 0.082 * wake) * pitch))
                if extent == 1 and not hop.wraps:
                    x, y = pixel(hop, pitch, noc)
                    strip = wake_strip(pitch, pixels, hop.start[0] == hop.end[0])
                    p.drawImage(x - pixels, y - pixels, strip)
                    continue
                for j in range(int(extent * 9) + 1):
                    x, y = pixel(hop, pitch, j / 9)
                    p.drawImage(x - pixels, y - pixels, stamp(pixels))
        p.end()
        values = density.convertToFormat(QImage.Format.Format_Grayscale8)
        values.reinterpretAsFormat(QImage.Format.Format_Indexed8)
        values.setColorTable(palette(noc, fluid.glow))
        yield values


def radius_for_bytes(size, capacity, radius, gain=1):
    """One full L1 bank fills one core disk. Magnification scales area, never the byte count."""
    return radius * math.sqrt(min(1, gain * size / capacity)) if capacity and size else 0.0


def drop(p, center, radius, color, stretch=1.0):
    if radius <= 0:
        return
    # The two axes vary inversely: even elongated drops keep area πr².
    p.setPen(Qt.PenStyle.NoPen)
    if radius < 0.5:
        # Distribute subpixel area as opacity. Rounding these to a solid
        # one-pixel dot exaggerates small messages by orders of magnitude.
        value = QColor(color)
        value.setAlphaF(math.pi * radius**2)
        p.fillRect(math.floor(center.x()), math.floor(center.y()), 1, 1, value)
        return
    if radius < 1:
        p.setBrush(QColor(color))
    else:
        body = QRadialGradient(center, radius * max(stretch, 1 / stretch))
        body.setColorAt(0, QColor("#f4ffff"))
        body.setColorAt(0.6, QColor(color))
        body.setColorAt(1, QColor(color).darker(145))
        p.setBrush(body)
    p.drawEllipse(center, radius * stretch, radius / stretch)


def positions(packet, progress, grid, chip, stretch=1.0):
    """Traverse shared links once, then split off a copy at every receiving router."""
    x, y, pitch = grid

    def center(point):
        return QPointF(x + (point[0] + 0.5) * pitch, y + (point[1] + 0.5) * pitch)

    distance = len(packet.levels) + LANDING
    head = progress * distance
    level = int(head)
    color = NOC_HEAT[packet.noc]
    if level < len(packet.levels):
        for hop in packet.levels[level]:
            segments = lane_segments(hop, grid, continuous=True)
            if level == 0:
                # Only change the outgoing stub on a wrap, never cross the grid.
                segments[0] = center(packet.source), segments[0][1]
            pos = pulse_position(segments, head - level)
            vertical = hop.start[0] == hop.end[0]
            yield pos, 1 / stretch if vertical else stretch, color

    # TT-NPE reports one completion for the multicast. Earlier branches
    # approach their own centres while the trunk continues to farther sinks.
    for target in packet.targets:
        depth = packet.depth[target]
        if depth and head >= depth:
            router = junction(target, packet.noc, grid)
            fraction = (head - depth) / (distance - depth)
            # Blend only at the receiving SRAM. DRAM ports lead to separate channel disks.
            landing = color
            if chip.tiles.get(target) == "Tensix":
                landing = QColor(color_table((color, TEAL))[round(255 * fraction)])
            yield router + (center(target) - router) * fraction, 1, landing


def paint_liquid(painter, grid, dispatch, cycle, fluid):
    x, y, s = grid
    area = QRectF(x - s, y - s, (dispatch.chip.width + 2) * s, (dispatch.chip.height + 2) * s)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
    # Limit texture size during dense bursts; never discard a route or transfer.
    active = dispatch.active(int(cycle) // dispatch.width)
    dense = len(active) > 64
    pitch = max(24, min(26 if dense else 56, round(s)))
    for image in field(dispatch, cycle, fluid, pitch):
        painter.drawImage(area, image)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
    for packet in active:
        if not packet.start <= cycle < packet.end or not packet.levels:
            continue
        progress = (cycle - packet.start) / (packet.end - packet.start)
        r = radius_for_bytes(packet.size, dispatch.chip.l1, s * CORE_RADIUS, fluid.l1_gain)
        stretch = 1 + fluid.viscosity / 100 * math.sin(math.pi * progress)
        for pos, aspect, color in positions(packet, progress, grid, dispatch.chip, stretch):
            drop(painter, pos, r, color, aspect)
    painter.restore()
