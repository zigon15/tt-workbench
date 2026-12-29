"""Blackhole NoC link and endpoint maps for individual and aggregate transfers."""

import math
from html import escape

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPathStroker, QPen
from PySide6.QtWidgets import QToolTip, QWidget

from tt_explorer.analysis.operations import size_text
from tt_explorer.chip.controls import (
    DEMAND_NOTE,
    OPTIONS,
    demand_details,
    difference_text,
    metric_text,
)
from tt_explorer.chip.flows import Routes
from tt_explorer.chip.heatmap import BORDER, compare_field, heat_field, normalized
from tt_explorer.chip.links import (
    draw_head,
    draw_lane,
    endpoint_curve,
    hit_link,
    junction,
    lane_segments,
    pulse_position,
)
from tt_explorer.chip.memory import gutters, memory_html, paint_memory, tooltip
from tt_explorer.ui.formatting import coord, link_name, rate_text
from tt_explorer.ui.rich_text import table
from tt_explorer.ui.style import (
    ACTIVE_TENSIX,
    BG,
    BRIGHT,
    MUTED,
    NETWORKS,
    SHARED,
    SUB,
    TEXT,
    TILES,
    font,
    tile_ink,
    tint,
)
from tt_memory.occupancy import Snapshot
from tt_trace.traffic import METRICS, MapMetrics, paths

LABELS = {"Ethernet": "E", "ARC": "A", "PCIe": "P", "Router": "·", "Harvested": "×"}


class ChipMap(QWidget):
    picked = Signal(object)
    link_picked = Signal(object)
    pair_picked = Signal(object)
    preview_changed = Signal()
    zoom_changed = Signal(int)
    focused = Signal()

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.zoom = 1.0
        self.offset = QPointF()
        self.drag = None
        self.setMinimumHeight(145)
        self.chip = None
        self.group = None
        self.memory = Snapshot()
        self.show_memory = False
        self.memory_boundary = False
        self.selected = None
        self.mode = "links"
        self.selected_link = None
        self.selected_pair = None
        self.choices = []
        self.flow_index = None
        self.loads = {}
        self.expand_shared = False
        self.history = []
        self.arrow_key = "bytes"
        self.heat_key = "pressure_pct"
        self.heat_mode = "combined"
        self.comparison = {}
        self.router_peaks = {}
        self.arrow_max = self.heat_max = None
        self.heat_opacity = 55
        self.show_arrows = True
        self.tooltips = False
        self.hover_direction = "both"
        self.max_depth = 1
        self.progressive = True
        self.expand_timer = QTimer(self)
        self.expand_timer.setInterval(2000)
        self.expand_timer.timeout.connect(self.expand_hover)
        self.palette_name = "Thermal"
        self.field = None
        self.field_key = None
        self.map_data = MapMetrics()
        self.arrow_values = {}
        self.tile_heat = {}
        self.link_heat = {}
        self.transfers = []
        self.set_transfers([], self.map_data)
        self.network = None
        self.clock = None
        self.progress = 0.0

    @property
    def has_gutters(self):
        return self.show_memory

    def layout_grid(self):
        width = self.chip.width + (5 if self.has_gutters else 0)
        scale = min((self.width() - 55) / width, (self.height() - 46) / self.chip.height)
        scale *= self.zoom
        x = (self.width() - self.chip.width * scale) / 2 + 5 + self.offset.x() * scale
        y = (self.height() - self.chip.height * scale) / 2 + 7 + self.offset.y() * scale
        return x, y, scale

    def pan(self, offset):
        # Store the displacement in tiles, so resizing a pane preserves its focus.
        bound = (1 - 1 / self.zoom) / 2
        dx, dy = (
            (self.chip.width + (5 if self.has_gutters else 0)) * bound,
            self.chip.height * bound,
        )
        self.offset = QPointF(max(-dx, min(dx, offset.x())), max(-dy, min(dy, offset.y())))
        self.set_hover()
        QToolTip.hideText()
        self.update()

    def zoom_at(self, factor, position=None):
        if not self.chip:
            return
        old_scale = self.layout_grid()[2]
        self.zoom = max(1.0, min(8.0, self.zoom * factor))
        new_scale = self.layout_grid()[2]
        center = QPointF(self.width() / 2 + 5, self.height() / 2 + 7)
        anchor = center if position is None else position
        self.pan(self.offset + (anchor - center) * (1 / new_scale - 1 / old_scale))
        self.zoom_changed.emit(round(100 * self.zoom))

    def fit(self):
        self.zoom = 1.0
        self.offset = QPointF()
        self.set_hover()
        self.zoom_changed.emit(100)
        self.update()

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta and self.chip:
            self.focused.emit()
            self.zoom_at(1.2 ** (delta / 120), event.position())
            event.accept()
        else:
            event.ignore()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.point_at(event) is None:
            self.fit()

    def point_at(self, event):
        if self.chip:
            x, y, scale = self.layout_grid()
            point = (
                math.floor((event.position().x() - x) / scale),
                math.floor((event.position().y() - y) / scale),
            )
            if point in self.chip.tiles:
                return point
            if self.has_gutters:
                for _, port, center in gutters(self.chip, (x, y, scale)):
                    delta = event.position() - center
                    if delta.x() ** 2 + delta.y() ** 2 <= (0.9 * scale) ** 2:
                        return port
        return None

    def link_at(self, pos):
        if (
            self.mode != "endpoints"
            and self.chip
            and (
                self.show_arrows
                or (self.heat_opacity and self.link_heat and self.field is not None)
            )
        ):
            grid = self.layout_grid()
            self.update_geometry(grid)
            return hit_link(self.geometry_by_link, pos, min(6, grid[2] * 0.17))
        return None

    @property
    def pinned(self):
        return any(x is not None for x in (self.selected, self.selected_link, self.selected_pair))

    @property
    def inspecting(self):
        return self.preview is not None or self.pinned or self.selection is not None

    def pair_at(self, pos):
        if self.mode != "endpoints" or not self.show_arrows or not self.chip:
            return None
        grid = self.layout_grid()
        self.update_geometry(grid)
        for edge in self.visible_pairs():
            # Keep tile centres available for inspecting the entire tile.
            if self.pair_hits[edge].contains(pos) and all(
                (pos - junction(pt, edge[2], grid)).manhattanLength() > grid[2] * 0.27
                for pt in edge[:2]
            ):
                return edge
        return None

    def set_hover(self, *, tile=None, link=None, pair=None):
        if (tile, link, pair) == (self.hover, self.hover_link, self.hover_pair):
            return
        self.reset_preview()
        self.hover, self.hover_link, self.hover_pair = tile, link, pair
        if tile is not None:
            self.connections = self.overview.connections(tile, self.hover_direction, self.max_depth)
            self.reachable_depth = max(self.connections.values(), default=0)
            self.hover_depth = (
                min(1, self.reachable_depth) if self.progressive else self.reachable_depth
            )
            self.preview = self.overview.project(self.chip, self.connections, self.hover_depth)
            if self.hover_depth < self.reachable_depth:
                self.expand_timer.start()
        elif link or pair:
            self.preview = self.overview.preview_edge(self.chip, link, pair)
        self.preview_changed.emit()
        self.update()

    def reset_preview(self):
        self.expand_timer.stop()
        self.connections = {}
        self.hover_depth = self.reachable_depth = 0
        self.preview = None
        self.hover = self.hover_link = self.hover_pair = None
        if self.tooltips:
            QToolTip.hideText()

    def expand_hover(self):
        if self.hover_depth >= self.reachable_depth:
            self.expand_timer.stop()
            return
        self.hover_depth += 1
        self.preview = self.overview.project(self.chip, self.connections, self.hover_depth)
        if self.hover_depth == self.reachable_depth:
            self.expand_timer.stop()
        self.preview_changed.emit()
        self.update()

    def hideEvent(self, event):
        self.set_hover()
        super().hideEvent(event)

    def load_commands(self, transfers, data):
        self.loads = data.links
        self.expand_shared = False
        self.choices = []
        self.flow_index = None
        if self.selected_link or self.selected_pair:
            matches = Routes(data.flows).matching(link=self.selected_link, pair=self.selected_pair)
            self.choices = sorted(matches, key=lambda f: -f.size)
            selected = {id(t) for flow in matches for t in flow.commands}
            transfers = [t for t in transfers if id(t) in selected]
        return transfers

    def name(self, point):
        kind = self.chip.tiles.get(point, "External")
        if kind == "DRAM":
            return f"DRAM channel {self.chip.bank[point]}"
        return kind

    def endpoint(self, point):
        if point is None:
            return "Unknown"
        if point in self.chip.bank:
            return f"DRAM D{self.chip.bank[point]} {coord(point)}"
        return f"{self.name(point)} {coord(point)}"

    def traffic_at(self, point):
        row = self.map_data.tiles[point]
        return row["injected_bytes"], row["received_bytes"]

    def set_transfers(self, transfers, data, selection=None):
        self.transfers = transfers
        self.selection = selection
        self.issue_window = None
        self.routes = data.links
        self.overview = Routes(data.flows)
        self.reset_preview()
        self.geometry_by_link = {}
        self.last_grid = None
        self.update()

    @property
    def dense(self):
        return len(self.map_data.pairs) > 32

    def configure_metrics(self, data, controls, peaks):
        """Compute the two visual channels once, outside animation paints."""
        self.arrow_key = controls.arrow.currentData()
        self.heat_mode = controls.effective_mode(self.network, data.timed)
        self.heat_key = controls.heat.currentData()
        self.show_arrows = controls.show_arrows.isChecked()
        if self.tooltips and not controls.tooltips.isChecked():
            QToolTip.hideText()
        self.tooltips = controls.tooltips.isChecked()
        hover = (
            controls.direction.currentData(),
            controls.depth.currentData(),
            controls.progressive.isChecked(),
            round(controls.delay.value() * 1000),
        )
        if hover != (
            self.hover_direction,
            self.max_depth,
            self.progressive,
            self.expand_timer.interval(),
        ):
            self.hover_direction, self.max_depth, self.progressive, delay = hover
            self.expand_timer.setInterval(delay)
            if self.hover is not None:
                point = self.hover
                self.reset_preview()
                self.set_hover(tile=point)
        if not self.show_arrows and self.hover_pair:
            self.set_hover()
        domain = "pairs" if self.mode == "endpoints" else "links"
        rows = getattr(data, domain)
        shared = self.mode == "shared" and not self.pinned and not self.selection
        visible = {hop for hop in self.routes if self.loads[hop]["shared"]} if shared else None
        self.arrow_values = {
            edge: row[self.arrow_key]
            for edge, row in rows.items()
            if visible is None or edge in visible
        }
        self.tile_heat = (
            {} if self.heat_key == "off" else data.outgoing(domain, self.heat_key, visible)
        )
        self.link_heat = {}
        if domain == "links" and self.heat_key in METRICS:
            self.link_heat = {hop: rows[hop][self.heat_key] for hop in self.arrow_values}

        def limit(key, values):
            if not any(v is not None for v in values.values()):
                return None
            return peaks.get((domain if key in METRICS else "tiles", key))

        self.arrow_max = limit(self.arrow_key, self.arrow_values)
        self.heat_max = limit(self.heat_key, self.link_heat or self.tile_heat)
        self.comparison = {}
        if self.heat_mode != "combined":
            self.comparison = data.compare(domain, self.heat_key, visible)
            if self.heat_key not in METRICS:
                # A combined tile total can be larger than either individual fabric.
                self.heat_max = peaks.get(("noc_tiles", self.heat_key))
            if self.heat_key == "pressure_pct" and self.heat_max is not None:
                self.heat_max = 100
            if self.heat_mode == "imbalance" and not any(
                delta is not None for _, _, delta in self.comparison.values()
            ):
                self.heat_max = None
        field_key = (domain, shared, self.heat_mode, self.heat_key, self.heat_max)
        if data is not self.map_data or self.field_key != field_key:
            self.field_key = field_key
            self.router_peaks = {}
            scale = (self.heat_max, False, 1.5, 0.9)
            if self.heat_mode == "combined":
                self.field = heat_field(
                    self.chip,
                    {} if self.link_heat else self.tile_heat,
                    self.link_heat,
                    *scale,
                    self.palette_name,
                )
            else:
                self.field = compare_field(
                    self.chip, self.comparison, self.link_heat, *scale, self.heat_mode
                )
        self.map_data = data
        controls.legend.refresh(self)
        self.update()

    def arrow_fraction(self, edge):
        value = self.arrow_values.get(edge)
        if edge not in self.arrow_values:  # Non-shared part of a previewed route.
            value = self.map_data.links.get(edge, {}).get(self.arrow_key)
        return normalized(value, self.arrow_max)

    def mousePressEvent(self, event):
        self.focused.emit()
        if event.button() == Qt.MouseButton.MiddleButton and self.chip:
            self.drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        link = self.link_at(event.position())
        if link is not None:
            self.link_picked.emit(None if link == self.selected_link else link)
            return
        pair = self.pair_at(event.position())
        if pair is not None:
            self.pair_picked.emit(None if pair == self.selected_pair else pair)
            return
        point = self.point_at(event)
        self.picked.emit(point if point != self.selected else None)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.drag = None
            self.unsetCursor()

    def pair_demand(self, pair):
        src, dst, noc = pair
        branches = paths(self.chip.width, self.chip.height, noc, src, (dst,))
        if not branches or not branches[0]:
            return "No directed link on this route."
        links = self.map_data.links
        hop = max(branches[0], key=lambda h: links[h]["bytes"])
        return f"Busiest link: {link_name(hop)}\n{demand_details(links[hop], self.group.ticks)}"

    def network_tooltip(self, point, text):
        if self.heat_mode == "combined" or not self.group:
            return text
        # Report original peaks, never values sampled from the interpolated texture.
        if not self.router_peaks:
            self.router_peaks = {
                key: self.map_data.compare("links", key)
                for key in ("pressure_pct", "bytes_per_tick", "flows", "distance_hops")
            }
        rows = [
            (
                f"<tr><td>Outgoing peaks {coord(point)}</td>"
                f'<td style="color:{NETWORKS[0]}">NoC 0</td>'
                f'<td style="color:{NETWORKS[1]}">NoC 1</td></tr>'
            )
        ]

        def add(label, key, values):
            cells = "".join(f"<td>{metric_text(key, v)}</td>" for v in values[:2])
            rows.append(f"<tr><td>{label}</td>{cells}</tr>")

        for key, peaks in self.router_peaks.items():
            add(METRICS[key][0], key, peaks.get(point, (None, None, None)))
        samples = self.comparison.get(point, (None, None, None))
        if self.heat_key not in self.router_peaks or self.mode != "links":
            add(f"Heat · {OPTIONS[self.heat_key][0]}", self.heat_key, samples)
        summary = "<table cellspacing='4'>" + "".join(rows) + "</table>"
        if self.heat_mode == "imbalance":
            summary += f"Heat Δ (0 − 1): {difference_text(self.heat_key, samples[2])}"
        return "<qt>" + escape(text).replace("\n", "<br>") + summary + "</qt>"

    def mouseMoveEvent(self, event):
        if self.drag is not None and self.chip:
            self.pan(self.offset + (event.position() - self.drag) / self.layout_grid()[2])
            self.drag = event.position()
            return
        link = self.link_at(event.position())
        if link:
            if link != self.hover_link:
                self.set_hover(link=link)
                if not self.tooltips:
                    return
                use = self.routes[link]
                rate = use["bytes_per_tick"]
                text = (
                    f"{link_name(link)}\n{use['flows']} flows · {use['commands']} transfers"
                    f"\n{size_text(use['bytes'])} · {rate_text(rate, self.clock)}"
                )
                row = self.map_data.links.get(link)
                if row:
                    for key in dict.fromkeys(
                        (
                            self.arrow_key,
                            self.heat_key,
                            "distance_hops",
                            "byte_hops",
                        )
                    ):
                        if key in METRICS and key not in (
                            "bytes",
                            "bytes_per_tick",
                            "commands",
                            "flows",
                            "pressure_pct",
                        ):
                            text += f"\n{METRICS[key][0]}: {metric_text(key, row[key])}"
                    text += "\n" + demand_details(row, self.group.ticks) + "\n" + DEMAND_NOTE
                if use["shared"]:
                    text += "\nPreviewing the largest flow · Click to choose a flow"
                QToolTip.showText(
                    event.globalPosition().toPoint(), self.network_tooltip(link.start, text), self
                )
            return
        pair = self.pair_at(event.position())
        if pair:
            if pair != self.hover_pair:
                self.set_hover(pair=pair)
                if not self.tooltips:
                    return
                src, dst, noc = pair
                text = f"NoC {noc} · {self.endpoint(src)} → {self.endpoint(dst)}"
                if self.arrow_key != "pressure_pct":
                    text += f"\n{OPTIONS[self.arrow_key][0]}: {metric_text(self.arrow_key, self.arrow_values[pair])}"
                if "pressure_pct" in (self.arrow_key, self.heat_key):
                    text += "\n" + self.pair_demand(pair) + "\n" + DEMAND_NOTE
                QToolTip.showText(event.globalPosition().toPoint(), text, self)
            return
        point = self.point_at(event)
        if point != self.hover or self.hover_link or self.hover_pair:
            self.set_hover(tile=point)
            if point and (self.tooltips or self.show_memory):
                text = self.endpoint(point)
                if self.show_memory:
                    text += "\n" + tooltip(self.memory, self.chip, point)
                    if not self.tooltips:
                        QToolTip.showText(event.globalPosition().toPoint(), text, self)
                        return
                if self.heat_key != "off" and self.heat_mode == "combined":
                    prefix = "Peak outgoing " if self.heat_key in METRICS else ""
                    text += f"\n{prefix}{OPTIONS[self.heat_key][0]}: {metric_text(self.heat_key, self.tile_heat.get(point))}"
                if self.mode == "endpoints" and self.arrow_key in METRICS:
                    values = [
                        (dst, noc, value)
                        for (src, dst, noc), value in self.arrow_values.items()
                        if src == point
                    ]
                    for dst, noc, value in values[:4]:
                        text += f"\nNoC {noc} → {self.endpoint(dst)}: {metric_text(self.arrow_key, value)}"
                if self.group:
                    for label, size in zip(("Sent", "Received"), self.traffic_at(point)):
                        rate = size / self.group.ticks if self.group.ticks else None
                        text += f"\n{label}: {size_text(size)} · {rate_text(rate, self.clock)}"
                QToolTip.showText(
                    event.globalPosition().toPoint(), self.network_tooltip(point, text), self
                )

    def leaveEvent(self, event):
        self.set_hover()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(BG))
        if not self.chip:
            p.setPen(QColor(SUB))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No chip descriptor for this run")
            return
        x, y, s = self.layout_grid()
        center = Qt.AlignmentFlag.AlignCenter
        active = self.group.cores if self.group else {}
        tiles = []
        for point, kind in self.chip.tiles.items():
            cx, cy = point
            inset = 2 if self.mode == "endpoints" else s * 0.16
            rect = QRectF(x + cx * s + inset, y + cy * s + inset, s - 2 * inset, s - 2 * inset)
            shade = TILES[kind]
            io_bytes = self.map_data.tiles.get(point, {}).get("io_bytes")
            on = bool(io_bytes)
            if point in active and kind == "Tensix":
                shade = ACTIVE_TENSIX
            linked = (
                self.selected in self.chip.bank
                and self.chip.bank.get(point) == self.chip.bank[self.selected]
            )
            focus = point in (self.selected, self.hover)
            alpha = 95 if on else 48 if kind != "Tensix" or point in active else 32
            p.setBrush(tint(shade, alpha))
            p.setPen(
                QPen(
                    QColor(BRIGHT if focus else shade),
                    2.5 if focus else 1.7 if linked or on else 0.8,
                )
            )
            p.drawRoundedRect(rect, 4, 4)
            tiles.append((point, kind, rect, shade, alpha, focus, io_bytes))

        # Keep the route legible above the heat during inspection.
        opacity = self.heat_opacity * (0.3 if self.inspecting and self.show_arrows else 1)
        overlay = self.field is not None and self.heat_opacity > 0
        if overlay:
            area = QRectF(
                x - BORDER * s,
                y - BORDER * s,
                (self.chip.width + 2 * BORDER) * s,
                (self.chip.height + 2 * BORDER) * s,
            )
            p.save()
            p.setOpacity(opacity / 100)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(area, self.field)
            p.restore()

        # Restore labels and selection marks above the heat.
        p.setFont(font(10, mono=True))
        p.setPen(QColor(MUTED))
        # The time controls can leave less vertical space in a split pane.
        # Keep coordinates legible when fitting the whole chip at a small pitch.
        step_x = max(
            1, math.ceil((p.fontMetrics().horizontalAdvance(str(self.chip.width - 1)) + 3) / s)
        )
        step_y = max(1, math.ceil(p.fontMetrics().height() / s))
        for n in range(0, self.chip.width, step_x):
            p.drawText(
                QRectF(x + (n + (1 - step_x) / 2) * s, y - 19, step_x * s, 18), center, str(n)
            )
        for n in range(0, self.chip.height, step_y):
            p.drawText(
                QRectF(x - 24, y + (n + (1 - step_y) / 2) * s, 22, step_y * s), center, str(n)
            )
        p.setFont(font(max(9, min(13, int(s * 0.36))), True))
        for point, kind, rect, shade, alpha, focus, io_bytes in tiles:
            if focus:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(BRIGHT), 2.5))
                p.drawRoundedRect(rect, 4, 4)
            if overlay:
                u = (rect.center().x() - area.x()) / area.width()
                v = (rect.center().y() - area.y()) / area.height()
                sample = self.field.pixelColor(
                    int(u * self.field.width()), int(v * self.field.height())
                )
                ink = tile_ink(sample.name(), round(255 * opacity / 100))
            else:
                ink = tile_ink(shade, alpha)
            tag = LABELS.get(kind, "")
            if kind == "DRAM":
                bank = self.chip.bank[point]
                tag = f"D{bank}" if s >= 24 else str(bank)
                for network in (0, 1):
                    if (
                        self.network in (None, network)
                        and self.chip.endpoints.get((bank, network)) == point
                    ):
                        p.setPen(QPen(QColor(NETWORKS[network]), 2.6))
                        p.drawLine(rect.topLeft(), rect.topRight())
            if tag and rect.width() >= p.fontMetrics().horizontalAdvance(tag):
                p.setPen(QColor(ink if io_bytes or overlay else SUB if kind == "Router" else shade))
                p.drawText(rect, center, tag)
            if (
                self.mode == "endpoints"
                and kind == "Tensix"
                and self.dense
                and io_bytes
                and s >= 25
            ):
                p.setPen(QColor(ink))
                p.setFont(font(10, True))
                p.drawText(rect, center, f"{io_bytes / 1024:.2g}")
                p.setFont(font(max(9, min(13, int(s * 0.36))), True))
            elif kind == "Tensix" and point in active and not self.show_memory:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(ink if io_bytes or overlay else ACTIVE_TENSIX))
                p.drawEllipse(rect.center(), s * 0.095, s * 0.095)
        if self.has_gutters:
            paint_memory(
                p,
                (x, y, s),
                self.chip,
                self.memory if self.show_memory else None,
                self.selected,
                boundary=self.memory_boundary,
                levels=getattr(self, "levels", None) if self.memory_boundary else None,
            )
        if self.show_arrows:
            grid = x, y, s
            self.update_geometry(grid)
            routes = self.preview or self.overview
            if self.inspecting and routes.links:
                p.fillRect(QRectF(x, y, s * self.chip.width, s * self.chip.height), tint(BG, 165))
            if self.mode == "endpoints":
                if not self.visible_pairs():
                    return
                self.paint_endpoints(p, grid, routes)
            else:
                self.paint_links(p, grid, routes)
                if self.mode == "shared" and not self.inspecting:
                    return
            self.paint_markers(p, grid, routes)

    def visible_pairs(self):
        if self.dense and not self.inspecting:
            return ()
        routes = self.preview if self.dense and self.preview else self.overview
        return routes.pairs

    def paint_endpoints(self, p, grid, routes):
        for edge in self.visible_pairs():
            p.setOpacity(routes.opacity(edge))
            curve = self.curves[edge]
            color = NETWORKS[edge[2]]
            active = edge in routes.pairs
            width = (2.4 if self.inspecting and active else 1) + 5 * self.arrow_fraction(edge)
            p.setPen(QPen(tint(color, 230 if active else 36), width))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(curve)
            if active:
                draw_head(p, curve.pointAtPercent(0.6), curve.pointAtPercent(1), grid[2], color)
                if len(routes.pairs) <= 32 or (routes.depths and routes.depths[edge] == 1):
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(TEXT))
                    p.drawEllipse(curve.pointAtPercent(self.progress), 2.5, 2.5)
        p.setOpacity(1)

    def update_geometry(self, grid):
        if self.mode == "endpoints":
            if self.last_grid != grid:
                self.last_grid = grid
                self.curves = {}
                self.pair_hits = {}
                self.stroke = QPainterPathStroker()
                self.stroke.setWidth(min(12, grid[2] * 0.34))
            # Dense maps only need geometry for the tile under inspection.
            for edge in self.visible_pairs():
                if edge not in self.curves:
                    src, dst, noc = edge
                    paired = (src, dst, 1 - noc) in self.overview.pairs
                    self.curves[edge] = endpoint_curve(edge, grid, paired)
                    self.pair_hits[edge] = self.stroke.createStroke(self.curves[edge])
            return
        if self.last_grid != grid:
            self.last_grid = grid
            self.lanes = {link: lane_segments(link, grid, continuous=True) for link in self.routes}
            self.geometry_by_link = {
                link: lane_segments(link, grid)
                for link in self.routes
                if self.mode != "shared"
                or self.pinned
                or self.selection
                or self.loads[link]["shared"]
            }

    def paint_links(self, p, grid, routes):
        pitch = grid[2]
        focus = self.hover_link or self.selected_link
        active = routes.links if self.inspecting else self.geometry_by_link.keys()
        if self.preview:
            for link in self.geometry_by_link.keys() - active:
                draw_lane(p, self.lanes[link], NETWORKS[link.noc], 1, 38)
        for link in active:
            p.setOpacity(routes.opacity(link))
            width = (2.4 if self.inspecting else 1) + max(
                0, min(5, pitch * 0.145 - 1)
            ) * self.arrow_fraction(link)
            if link == focus:
                draw_lane(p, self.lanes[link], BRIGHT, width + 4, 105)
            color = (
                SHARED
                if self.routes[link]["shared"] and not self.inspecting
                else NETWORKS[link.noc]
            )
            draw_lane(p, self.lanes[link], color, width, 245 if self.inspecting else 205)
        compact = self.dense and not self.inspecting
        for link in routes.last_hops & active:
            p.setOpacity(routes.opacity(link))
            draw_head(p, *self.lanes[link][-1], pitch, NETWORKS[link.noc], compact=compact)
        p.setOpacity(1)
        if compact:
            return
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(BRIGHT))
        for hop, fraction in routes.moving(self.progress):
            if hop in active:
                p.setOpacity(routes.opacity(hop))
                p.drawEllipse(pulse_position(self.lanes[hop], fraction), 2.5, 2.5)
        p.setOpacity(1)

    def paint_markers(self, p, grid, routes):
        x, y, pitch = grid
        if self.dense and not self.inspecting:
            p.setPen(Qt.PenStyle.NoPen)
            for point, noc in routes.sources:
                p.setBrush(QColor(NETWORKS[noc]))
                p.drawEllipse(junction(point, noc, grid), 2.5, 2.5)
            return
        radius = min(6, pitch * 0.2)
        for point, noc in routes.receivers:
            p.setOpacity(routes.opacity((point, noc)))
            inset = pitch * (0.12 if self.mode == "endpoints" else 0.16)
            rect = QRectF(x + point[0] * pitch, y + point[1] * pitch, pitch, pitch)
            p.setPen(QPen(QColor(NETWORKS[noc]), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect.adjusted(inset, inset, -inset, -inset), 4, 4)
        for point, noc in routes.sources:
            p.setOpacity(routes.opacity((point, noc)))
            p.setPen(QPen(QColor(BRIGHT), 1.3))
            p.setBrush(QColor(NETWORKS[noc]))
            p.drawEllipse(junction(point, noc, grid), radius, radius)
        p.setOpacity(1)
        if not self.inspecting or len(routes.flows) != 1:
            return
        # Label a single flow without covering adjacent receivers or wrapping off screen.
        occupied = []
        for point, noc in routes.sources | routes.receivers:
            pos = junction(point, noc, grid)
            occupied.append(QRectF(pos.x() - radius, pos.y() - radius, radius * 2, radius * 2))
        if self.mode == "endpoints":
            occupied.extend(self.pair_hits[edge] for edge in routes.pairs)
        p.setFont(font(11, True))
        for source, points in ((True, routes.sources), (False, routes.receivers)):
            for point, noc in sorted(points):
                pos = junction(point, noc, grid)
                if not self.rect().contains(pos.toPoint()):
                    continue
                text = ("From " if source else "To ") + self.endpoint(point)
                width = p.fontMetrics().horizontalAdvance(text) + 12
                offset = min(0.35 * pitch, 24) + 10
                if source == (noc == 0):
                    offset = -offset
                for dy in (offset, -offset):
                    rect = QRectF(pos.x() - width / 2, pos.y() + dy - 9, width, 18)
                    rect.moveLeft(max(0, min(self.width() - width, rect.left())))
                    if QRectF(self.rect()).contains(rect) and not any(
                        shape.intersects(rect) for shape in occupied
                    ):
                        break
                else:
                    continue
                occupied.append(rect)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(BG))
                p.drawRoundedRect(rect, 4, 4)
                p.setPen(QColor(NETWORKS[noc]))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def shared_links(self):
        busy = sorted(
            (k for k, v in self.loads.items() if v["shared"]),
            key=lambda k: (-self.loads[k]["bytes"], -self.loads[k]["flows"], k),
        )
        if not busy:
            return ""
        html = f"<h4>SHARED LINKS · {len(busy)} / {len(self.loads)}</h4>"
        limit = 3
        for index, hop in enumerate(busy):
            if index == limit:
                action = "Show less" if self.expand_shared else f"Show more ({len(busy) - limit})"
                html += f'<p><a href="shared:toggle">{action}</a></p>'
                if not self.expand_shared:
                    break
            use = self.loads[hop]
            key = ",".join(map(str, (hop.noc, *hop.start, *hop.end)))
            html += (
                f'<p><a href="link:{key}">{link_name(hop)}</a><br>'
                f"{use['flows']} flows · {use['commands']} commands · {size_text(use['bytes'])}</p>"
            )
        return html

    def flow_summary(self):
        if not self.inspecting:
            return ""
        flows = (self.preview or self.overview).flows
        if not flows and self.hover is not None and self.overview.flows:
            direction = "" if self.hover_direction == "both" else self.hover_direction + " "
            return f"No {direction}connections at {coord(self.hover)}"
        if not flows:
            return ""
        if len(flows) > 1:
            depth = f" · Depth {self.hover_depth}" if self.hover_depth > 1 else ""
            return f"{len(flows)} flows · {size_text(sum(f.size for f in flows))}{depth}"
        flow = flows[0]
        dst = (
            self.endpoint(flow.targets[0])
            if len(flow.targets) == 1
            else f"{len(flow.targets)} receivers"
            if flow.targets
            else "Unknown"
        )
        hops = flow.route_hops
        distance = "Route unavailable" if hops is None else f"{hops} hop{'s' if hops != 1 else ''}"
        return (
            f'<b style="color:{NETWORKS[flow.noc]}">● {self.endpoint(flow.source)} → {dst}</b>'
            f" · {size_text(flow.size)} · {distance} · NoC {flow.noc} · {flow.direction}"
        )

    def flow_choices(self):
        html = "<h4>FLOWS</h4>"
        if len(self.choices) > 1:
            html += '<p><a href="flow:all">Show all flows</a></p>'
        for index, flow in enumerate(self.choices):
            dst = ", ".join(self.endpoint(pt) for pt in flow.targets)
            title = f"{self.endpoint(flow.source)} → {dst}"
            if self.flow_index == index:
                title = f"<b>● {title}</b>"
            first, last = flow.commands[0], flow.commands[-1]
            ticks = str(first.timestamp)
            if first.timestamp != last.timestamp:
                ticks += f"–{last.timestamp}"
            count = len(flow.commands)
            html += (
                f'<p><a href="flow:{index}">{title}</a><br>'
                f"{flow.direction} · {size_text(flow.size)} · "
                f"{count} command{'s' if count != 1 else ''} · issue tick {ticks}</p>"
            )
        return html

    def pinned_link(self):
        link = self.selected_link
        html = (
            f"<h4>PINNED LINK · MODELED</h4><b>{link_name(link)}</b>"
            ' &nbsp; <a href="clear:link">Clear</a>'
        )
        if link in self.loads:
            use = self.loads[link]
            rate = use["bytes_per_tick"]
            html += table(
                [
                    ("Distinct flows", use["flows"]),
                    ("Commands", use["commands"]),
                    ("Payload", size_text(use["bytes"])),
                    ("Dispatch average", rate_text(rate, self.clock)),
                ]
            )
            metrics = self.map_data.links.get(link)
            if metrics:
                if metrics["commands"] != use["commands"]:
                    html += f"<h4>SELECTED {self.selection or 'FLOW'}</h4>"
                html += self.metric_table(metrics, demand_details(metrics, self.group.ticks))
            html += self.flow_choices()
        else:
            html += "<p>No matching commands</p>"
        if self.history:
            html += "<h4>DISPATCHES</h4>"
            for pos, title, size in self.history:
                html += f'<p><a href="op:{pos}">{escape(title)}</a> · {size_text(size)}</p>'
        return html

    def metric_table(self, metrics, demand):
        rows = [(METRICS[k][0], metric_text(k, metrics[k])) for k in METRICS if k != "pressure_pct"]
        return table(rows) + "<p>" + escape(demand).replace("\n", "<br>") + f"<br>{DEMAND_NOTE}</p>"

    def description(self):
        if not self.chip:
            return ""
        point = self.selected
        html = self.pinned_link() if self.selected_link else ""
        if self.selected_pair:
            src, dst, noc = self.selected_pair
            html += f"<h4>PINNED PAIR · NoC {noc}</h4>{self.endpoint(src)} → {self.endpoint(dst)}"
            html += ' &nbsp; <a href="clear:pair">Clear</a>'
            metrics = self.map_data.pairs.get(self.selected_pair)
            if metrics:
                html += self.metric_table(metrics, self.pair_demand(self.selected_pair))
            html += self.flow_choices()
        if point:
            c = self.chip
            html += f"<h4>{self.name(point)} {coord(point)}</h4>"
            if point in c.bank:
                bank = c.bank[point]
                html += table(
                    [
                        ("Channel capacity", size_text(c.dram)),
                        ("Endpoints", str(len(c.channels[bank]))),
                    ]
                )
                for noc in (0, 1):
                    endpoint = c.endpoints.get((bank, noc))
                    if endpoint:
                        html += f"<p>NoC {noc} worker endpoint: {coord(endpoint)}</p>"
            if c.tiles[point] == "Tensix":
                procs = self.group.cores.get(point, []) if self.group else []
                html += table(
                    [
                        ("Core L1", size_text(c.l1)),
                        ("Recorded RISCs", ", ".join(sorted(procs)) or "—"),
                    ]
                )
            if point in self.map_data.tiles:
                row = self.map_data.tiles[point]
                html += table(
                    [(OPTIONS[k][0], metric_text(k, v)) for k, v in row.items() if v is not None]
                )
        if self.show_memory:
            html += memory_html(self.memory, self.chip, point)
        html += "<h4>TRANSFERS</h4>"
        rows = self.transfers
        if self.issue_window is not None:
            start, end = self.issue_window
            html += f"<p>Issue ticks {start:,}–{end - 1:,} · rates use the dispatch span</p>"
        if self.group:
            summary = self.group.summary(rows)
            span = self.group.ticks
            html += table(
                [
                    ("Commands", len(rows)),
                    ("Kernel span", f"{span:,} ticks" if span else "Incomplete markers"),
                ]
            )
            for n, item in enumerate(summary["networks"]):
                if item["bytes"]:
                    html += f'<p style="color:{NETWORKS[n]}"><b>NoC {n}</b> · {size_text(item["bytes"])}</p>'
            if self.mode != "endpoints" and not self.selected_link:
                html += self.shared_links()
            sources = summary["sources"]
            limit = f" · 16 / {len(sources)}" if len(sources) > 16 else ""
            html += f"<h4>DATA SOURCES{limit}</h4>"
            for item in sources[:16]:
                n = item["noc"]
                point = item["xy"]
                source = self.endpoint(point)
                if point:
                    source = f'<a href="{point[0]},{point[1]}">{source}</a>'
                html += (
                    f"<p>{source} · NoC {n}<br>"
                    f"{size_text(item['bytes'])} · {rate_text(item['bytes_per_tick'], self.clock)}</p>"
                )
            limit = f" · 24 / {len(rows)}" if len(rows) > 24 else ""
            html += f"<h4>PAYLOAD DIRECTION{limit}</h4>"
            for t in rows[:24]:
                start = self.endpoint(t.source)
                end = ", ".join(self.endpoint(point) for point in t.destinations) or "Unknown"
                html += (
                    f"<p><b>NoC {t.noc} · {escape(t.kind.rstrip('_'))} · {size_text(t.size)}</b>"
                    f"<br><code>{start} → {end}</code>"
                    f"<br>{escape(t.proc)} · VC {t.vc} · tick {t.timestamp}</p>"
                )
                if t.src_addr is not None:
                    html += f"<code>Source address: {t.src_addr:#x}</code>"
        else:
            html += "<p>No matching NoC trace</p>"
        if self.clock:
            html += f"<p>Assumed clock · {self.clock} MHz</p>"
        return html
