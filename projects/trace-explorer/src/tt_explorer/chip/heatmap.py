"""Rasterize a continuous heat field in chip coordinates, independent of the camera."""

import math
from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QRadialGradient, qRgb

from tt_explorer.chip.links import lane_segments
from tt_explorer.ui.style import BG, BRIGHT, HEAT_PALETTES, NOC_HEAT


def normalized(value, maximum, log=False):
    if value is None or not maximum or value <= 0:
        return 0.0
    if log:
        return min(1.0, math.log1p(value) / math.log1p(maximum))
    return min(1.0, value / maximum)


# The texture follows the grid through zoom and pan. Keep wrap stubs inside its border.
PITCH = 16
BORDER = 0.16


@lru_cache(maxsize=8)
def color_table(colors):
    stops = [QColor(color).getRgb()[:3] for color in colors]
    colors = []
    for i in range(256):
        pos = i / 255 * (len(stops) - 1)
        j = min(int(pos), len(stops) - 2)
        colors.append(
            qRgb(*(round(a + (b - a) * (pos - j)) for a, b in zip(stops[j], stops[j + 1])))
        )
    return colors


def intensity_field(chip, tiles, links, maximum, log, spread, smoothing):
    """Place samples on router lanes or tile centers; blend before applying the palette.

    Take the strongest local contribution so that adjacent lanes cannot create an
    apparent pressure higher than either lane. A wrap has two separate lobes.
    """
    pad = PITCH * BORDER
    image = QImage(
        round(chip.width * PITCH + 2 * pad),
        round(chip.height * PITCH + 2 * pad),
        QImage.Format.Format_RGB32,
    )
    image.fill(0xFF000000)
    painter = QPainter(image)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Lighten)
    radius = spread * PITCH
    gradients = {}

    def sample(center, value):
        level = max(1, round(255 * normalized(value, maximum, log)))
        if level not in gradients:
            gradient = QRadialGradient(QPointF(), radius)
            # Interpolate from a sharp footprint to a smooth falloff.
            for i in range(13):
                t = i / 12
                intensity = round(level * (1 - t * t * (3 - 2 * t)))
                gradient.setColorAt(
                    1 - (1 - t) * max(0.01, smoothing), QColor(intensity, intensity, intensity)
                )
            gradients[level] = gradient
        painter.setBrushOrigin(center)
        painter.fillRect(
            QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius),
            gradients[level],
        )

    for (x, y), value in tiles.items():
        if value:
            sample(QPointF(pad + (x + 0.5) * PITCH, pad + (y + 0.5) * PITCH), value)
    for link, value in links.items():
        if value:
            for a, b in lane_segments(link, (pad, pad, PITCH)):
                for i in range(4):
                    sample(a + (b - a) * (i / 3), value)
    painter.end()
    return image


def colorize(image, colors):
    # Use Qt's raster conversion so no per-pixel Python or NumPy is needed.
    field = image.convertToFormat(QImage.Format.Format_Grayscale8)
    field.reinterpretAsFormat(QImage.Format.Format_Indexed8)
    field.setColorTable(color_table(colors))
    return field.convertToFormat(QImage.Format.Format_RGB32)


def heat_field(chip, tiles, links, maximum, log, spread, smoothing, palette):
    if not maximum or not (tiles or links):
        return None
    image = intensity_field(chip, tiles, links, maximum, log, spread, smoothing)
    return colorize(image, HEAT_PALETTES[palette])


def compare_field(chip, samples, links, maximum, log, spread, smoothing, mode):
    """Mix two equally scaled fields without letting their drawing order pick the hue."""
    if not maximum:
        return None
    tiles = ({}, {})
    lanes = ({}, {})
    if mode == "imbalance":
        # Compare the same physical router before interpolation, even though the
        # two networks travel in opposite directions on different lanes.
        for point, (_, _, delta) in samples.items():
            if delta:
                tiles[int(delta < 0)][point] = abs(delta)
    elif links:
        for hop, value in links.items():
            lanes[hop.noc][hop] = value
    else:
        for point, (a, b, _) in samples.items():
            tiles[0][point], tiles[1][point] = a, b
    fields = [
        intensity_field(chip, tiles[noc], lanes[noc], maximum, log, spread, smoothing)
        for noc in (0, 1)
    ]
    # Encode linear intensities for display so low loads remain visible on
    # the dark canvas. Both fabrics use the same transfer curve.
    fields = [
        colorize(image, ("#000000", "#808080", "#b4b4b4", "#dddddd", BRIGHT)) for image in fields
    ]
    # The common intensity min(a,b) is white in Dual NoC and dark for
    # imbalance. Only the excess intensity receives a fabric-specific colour.
    common = fields[0].copy()
    painter = QPainter(common)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Darken)
    painter.drawImage(0, 0, fields[1])
    painter.end()
    result = colorize(common, (BG, BRIGHT if mode == "dual" else BG))
    mix = QPainter(result)
    mix.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
    for image, color in zip(fields, NOC_HEAT):
        painter = QPainter(image)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Difference)
        painter.drawImage(0, 0, common)
        painter.end()
        mix.drawImage(0, 0, colorize(image, ("#000000", color)))
    mix.end()
    return result
