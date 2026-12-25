"""Blackhole NoC link and endpoint maps for individual and aggregate transfers."""

import math
from collections import Counter
from html import escape

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

from tt_trace.noc import link_loads, route

from .data import size_text
from .links import draw_lane, hit_link, lane_segments
from .style import (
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
from .widgets import table

LABELS = {"Ethernet": "E", "ARC": "A", "PCIe": "P", "Router": "·", "Harvested": "×"}


def coord(point):
    return f"({point[0]}, {point[1]})"


def rate_text(rate, clock=None):
    if rate is None:
        return "Rate unavailable"
    text = f"{rate:.3g} B/tick"
    if clock:
        text += f" · ~{rate * clock / 1000:.3g} GB/s"
    return text


class ChipMap(QWidget):
    picked = Signal(object)
    link_picked = Signal(object)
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
        self.selected = None
        self.mode = "links"
        self.selected_link = None
        self.hover_link = None
        self.loads = {}
        self.expand_shared = False
        self.history = []
        self.transfers = []
        self.set_transfers([])
        self.hover = None
        self.network = None
        self.clock = None
        self.progress = 0.0

    def layout_grid(self):
        scale = min((self.width() - 55) / self.chip.width, (self.height() - 46) / self.chip.height)
        scale *= self.zoom
        x = (self.width() - self.chip.width * scale) / 2 + 5 + self.offset.x() * scale
        y = (self.height() - self.chip.height * scale) / 2 + 7 + self.offset.y() * scale
        return x, y, scale

    def pan(self, offset):
        # Store the displacement in tiles, so resizing a pane preserves its focus.
        bound = (1 - 1 / self.zoom) / 2
        dx, dy = self.chip.width * bound, self.chip.height * bound
        self.offset = QPointF(max(-dx, min(dx, offset.x())), max(-dy, min(dy, offset.y())))
        self.hover = self.hover_link = None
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
        self.hover = self.hover_link = None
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
        return None

    def link_at(self, pos):
        if self.mode != "endpoints" and self.chip:
            grid = self.layout_grid()
            self.update_geometry(grid)
            return hit_link(self.geometry_by_link, pos, min(6, grid[2] * 0.17))
        return None

    def load_commands(self, transfers):
        self.loads = link_loads(self.chip, transfers)
        self.expand_shared = False
        self.hover_link = None
        if self.selected_link is not None:
            match = self.loads.get(self.selected_link)
            return match.commands if match else []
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
        tx = sum(t.size for t in self.transfers if t.source == point)
        rx = sum(t.size for t in self.transfers if point in t.destinations)
        return tx, rx

    def set_transfers(self, transfers):
        self.transfers = transfers
        self.routes = link_loads(self.chip, transfers)
        self.geometry_by_link = {}
        self.last_grid = None
        self.hover_link = None
        self.edges = Counter()
        self.touched = set()
        self.activity = Counter()
        for t in transfers:
            self.touched.add(t.issuer)
            self.activity[t.source] += t.size
            for a, b in t.edges():
                if a in self.chip.tiles and b in self.chip.tiles:
                    self.touched.update([a, b])
                    self.activity[b] += t.size
                    self.edges[a, b, t.noc] += t.size
        self.dense = len(self.edges) > 32
        self.peak = max(self.activity.values(), default=1) or 1
        self.update()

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
        point = self.point_at(event)
        self.picked.emit(point if point != self.selected else None)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.drag = None
            self.unsetCursor()

    def mouseMoveEvent(self, event):
        if self.drag is not None and self.chip:
            self.pan(self.offset + (event.position() - self.drag) / self.layout_grid()[2])
            self.drag = event.position()
            return
        link = self.link_at(event.position())
        if link != self.hover_link:
            self.hover_link = link
            self.hover = None
            self.update()
            if link:
                use = self.loads[link]
                rate = use.size / self.group.ticks if self.group.ticks else None
                text = (
                    f"{link_name(link)}\n{len(use.flows)} flows · {len(use.commands)} transfers"
                    f"\n{size_text(use.size)} · {rate_text(rate, self.clock)}"
                )
                for source, destinations in sorted(use.flows)[:3]:
                    dst = (
                        self.endpoint(destinations[0])
                        if len(destinations) == 1
                        else f"{len(destinations)} receivers"
                    )
                    text += f"\n{self.endpoint(source)} → {dst}"
                QToolTip.showText(event.globalPosition().toPoint(), text, self)
            else:
                QToolTip.hideText()
        if link:
            return
        point = self.point_at(event)
        if point != self.hover:
            self.hover = point
            self.update()
            if point:
                text = self.endpoint(point)
                if self.group:
                    for label, size in zip(("Sent", "Received"), self.traffic_at(point)):
                        rate = size / self.group.ticks if self.group.ticks else None
                        text += f"\n{label}: {size_text(size)} · {rate_text(rate, self.clock)}"
                QToolTip.showText(event.globalPosition().toPoint(), text, self)
            else:
                QToolTip.hideText()

    def leaveEvent(self, event):
        self.hover = None
        self.hover_link = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(BG))
        if not self.chip:
            p.setPen(QColor(SUB))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No chip descriptor for this run")
            return
        x, y, s = self.layout_grid()
        p.setFont(font(10, mono=True))
        p.setPen(QColor(MUTED))
        center = Qt.AlignmentFlag.AlignCenter
        for n in range(self.chip.width):
            p.drawText(QRectF(x + n * s, y - 19, s, 18), center, str(n))
        for n in range(self.chip.height):
            p.drawText(QRectF(x - 24, y + n * s, 22, s), center, str(n))
        edges = self.edges
        if self.dense:
            # Thousands of crossing arrows hide the cores. Paint a heat map
            # and reveal just the edges touching the hovered tile.
            edges = {
                k: v for k, v in edges.items() if self.hover is not None and self.hover in k[:2]
            }
        active = self.group.cores if self.group else {}
        p.setFont(font(max(9, min(13, int(s * 0.36))), True))
        for point, kind in self.chip.tiles.items():
            cx, cy = point
            inset = 2 if self.mode == "endpoints" else s * 0.16
            rect = QRectF(x + cx * s + inset, y + cy * s + inset, s - 2 * inset, s - 2 * inset)
            shade = TILES[kind]
            on = point in self.touched
            if point in active and kind == "Tensix":
                shade = ACTIVE_TENSIX
            linked = (
                self.selected in self.chip.bank
                and self.chip.bank.get(point) == self.chip.bank[self.selected]
            )
            focus = point in (self.selected, self.hover)
            intensity = (
                65 + int(175 * math.sqrt(self.activity[point] / self.peak)) if self.dense else 135
            )
            alpha = intensity if on else 48 if kind != "Tensix" or point in active else 32
            p.setBrush(tint(shade, alpha))
            ink = tile_ink(shade, alpha)
            p.setPen(
                QPen(
                    QColor(BRIGHT if focus else shade),
                    2.5 if focus else 1.7 if linked or on else 0.8,
                )
            )
            p.drawRoundedRect(rect, 4, 4)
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
            if tag:
                p.setPen(QColor(ink if on else SUB if kind == "Router" else shade))
                p.drawText(rect, center, tag)
            if (
                self.mode == "endpoints"
                and kind == "Tensix"
                and self.dense
                and self.activity[point]
                and s >= 25
            ):
                p.setPen(QColor(ink))
                p.setFont(font(10, True))
                p.drawText(rect, center, f"{self.activity[point] / 1024:.2g}")
                p.setFont(font(max(9, min(13, int(s * 0.36))), True))
            elif kind == "Tensix" and point in active:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(ink if on else ACTIVE_TENSIX))
                p.drawEllipse(rect.center(), s * 0.095, s * 0.095)
        if self.mode != "endpoints":
            self.paint_links(p, (x, y, s))
            return
        for (source, target, network), size in edges.items():
            if source == target:
                continue
            start = QPointF(x + (source[0] + 0.5) * s, y + (source[1] + 0.5) * s)
            stop = QPointF(x + (target[0] + 0.5) * s, y + (target[1] + 0.5) * s)
            vector = stop - start
            length = math.hypot(vector.x(), vector.y())
            normal = QPointF(-vector.y(), vector.x()) / length
            mid = (start + stop) / 2 + normal * min(length * 0.23, s * 1.5)
            direction = (stop - mid) / math.hypot(stop.x() - mid.x(), stop.y() - mid.y())
            side = QPointF(-direction.y(), direction.x())
            tip = stop - direction * s * 0.22
            curve = QPainterPath(start + vector / length * s * 0.18)
            curve.quadTo(mid, tip)
            color = NETWORKS[network]
            emphasis = self.hover in (source, target) or self.selected in (source, target)
            rate = size / self.group.ticks if self.group and self.group.ticks else None
            width = min(6, 1.25 + math.log2(1 + rate)) if rate else 1.25
            p.setPen(QPen(tint(color, 255 if emphasis or len(edges) < 6 else 148), width))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(curve)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(color))
            tail = tip - direction * min(10, s * 0.32)
            p.drawPolygon(QPolygonF([tip, tail + side * 4, tail - side * 4]))
            if len(edges) <= 18 or emphasis:
                p.setBrush(QColor(TEXT))
                p.drawEllipse(curve.pointAtPercent(self.progress), 3, 3)
            if rate is not None and (len(edges) <= 2 or emphasis and len(edges) <= 6):
                middle = curve.pointAtPercent(0.5)
                p.setFont(font(11, True))
                text = f"{rate:.3g} B/t"
                width = p.fontMetrics().horizontalAdvance(text) + 12
                rect = QRectF(middle.x() - width / 2, middle.y() - 23, width, 18)
                p.setBrush(QColor(BG))
                p.drawRoundedRect(rect, 4, 4)
                p.setPen(QColor(color))
                p.drawText(rect, center, text)

    def update_geometry(self, grid):
        if self.last_grid != grid:
            self.last_grid = grid
            self.geometry_by_link = {
                link: lane_segments(link, grid)
                for link in self.routes
                if self.mode != "shared" or self.selected_link or self.loads[link].shared
            }

    def paint_links(self, p, grid):
        self.update_geometry(grid)
        visible = self.geometry_by_link
        if not visible:
            return
        focus = self.hover_link or self.selected_link
        emphasized = set()
        if self.hover_link:
            for command in self.routes[self.hover_link].commands:
                emphasized.update(route(self.chip, command))
        peak = max(self.routes[k].size for k in visible)
        for link, segments in visible.items():
            if link == focus:
                continue
            use = self.routes[link]
            share = math.sqrt(use.size / max(1, peak))
            color = SHARED if use.shared else NETWORKS[link.noc]
            faint = emphasized and link not in emphasized
            opacity = 30 if faint else int(110 + 145 * share)
            width = min(grid[2] * 0.145, 1.2 + 4 * share)
            animated = not faint and (len(visible) < 90 or link in emphasized)
            draw_lane(p, segments, color, width, opacity, self.progress if animated else None)
        if focus in visible:
            draw_lane(p, visible[focus], BRIGHT, min(13, grid[2] * 0.35), 92)
            draw_lane(p, visible[focus], BRIGHT, min(6, grid[2] * 0.17), 255)

    def shared_links(self):
        busy = sorted(
            (k for k, v in self.loads.items() if v.shared),
            key=lambda k: (-self.loads[k].size, -len(self.loads[k].flows), k),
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
                f"{len(use.flows)} flows · {len(use.commands)} commands · {size_text(use.size)}</p>"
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
            rate = use.size / self.group.ticks if self.group.ticks else None
            html += table(
                [
                    ("Distinct flows", len(use.flows)),
                    ("Commands", len(use.commands)),
                    ("Payload", size_text(use.size)),
                    ("Dispatch average", rate_text(rate, self.clock)),
                ]
            )
            html += "<h4>FLOWS</h4>"
            flows = {}
            for n, t in enumerate(use.commands, 1):
                key = (t.source, t.destinations, t.kind, t.proc, t.vc)
                count, total, first, last = flows.get(key, (0, 0, n, n))
                flows[key] = (count + 1, total + t.size, first, n)
            for (src, targets, kind, proc, vc), (count, total, first, last) in sorted(
                flows.items(), key=lambda pair: -pair[1][1]
            ):
                dst = ", ".join(self.endpoint(x) for x in targets)
                ticks = str(use.commands[first - 1].timestamp)
                if last != first:
                    ticks += f"–{use.commands[last - 1].timestamp}"
                channel = f" · VC {vc}" if vc is not None and vc >= 0 else ""
                html += (
                    f'<p><a href="tx:{first}">{self.endpoint(src)} → {dst}</a><br>'
                    f"{escape(kind.rstrip('_'))} · {escape(proc)}{channel} · {size_text(total)}<br>"
                    f"{count} command{'s' if count > 1 else ''} · issue tick {ticks}</p>"
                )
        else:
            html += "<p>No matching commands</p>"
        if self.history:
            html += "<h4>DISPATCHES</h4>"
            for pos, title, size in self.history:
                html += f'<p><a href="op:{pos}">{escape(title)}</a> · {size_text(size)}</p>'
        return html

    def description(self):
        if not self.chip:
            return ""
        point = self.selected
        html = self.pinned_link() if self.selected_link else ""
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
            if self.group:
                tx, rx = self.traffic_at(point)
                html += table([("Sent", size_text(tx)), ("Received", size_text(rx))])
        html += "<h4>TRANSFERS</h4>"
        rows = self.transfers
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


def link_name(link):
    wrap = " · wrap" if link.wraps else ""
    return f"NoC {link.noc}  {coord(link.start)} → {coord(link.end)}{wrap}"
