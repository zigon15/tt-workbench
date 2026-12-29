"""Physical demand and liquid views over the same simulated cycle."""

from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QToolTip

from tt_explorer.ui.formatting import link_name
from tt_explorer.ui.style import BRIGHT, NETWORKS
from tt_trace.traffic import DEFAULT_CAPACITY

from .links import draw_head, draw_lane, hit_link, junction, lane_segments
from .liquid import Fluid, paint_liquid
from .map import ChipMap
from .memory import memory_html, paint_resident, tooltip
from .playback import Focus
from .residency import bank


class DemandMap(ChipMap):
    """Use the recorded map's chip geometry, with a separate selection and clock."""

    focus_changed = Signal()

    def __init__(self):
        super().__init__()
        self.show_arrows = False
        self.liquid = True
        self.fluid = Fluid()
        self.dispatch = None
        self.cycle = 0
        self.index = 0
        self.links = {}
        self.terminals = {}
        self.levels = {}
        self.tracked_link = None
        self.picked.connect(self.follow_tile)
        self.link_picked.connect(self.follow_link)

    @property
    def focus(self):
        return Focus(self.network, self.selected, self.tracked_link)

    @property
    def has_gutters(self):
        return self.liquid or self.show_memory

    def follow_tile(self, point):
        self.selected, self.tracked_link = point, None
        self.focus_changed.emit()

    def follow_link(self, hop):
        self.selected = None
        self.tracked_link = None if self.tracked_link == hop else hop
        self.focus_changed.emit()

    def present(self, dispatch, cycle=0):
        if dispatch is not self.dispatch or (dispatch and dispatch.focus != self.focus):
            self.last_grid = None
        self.dispatch, self.cycle = dispatch, cycle
        self.levels = dispatch.residency.levels(cycle) if dispatch and dispatch.residency else {}
        if dispatch:
            dispatch.filter(self.focus)
            self.index = int(cycle) // dispatch.width
            self.links, self.terminals = (
                dispatch.samples(self.index) if cycle < dispatch.end else ({}, {})
            )
        else:
            self.links, self.terminals = {}, {}
        self.update()

    def link_at(self, pos):
        if not self.dispatch:
            return None
        grid = self.layout_grid()
        if grid != self.last_grid:
            self.last_grid = grid
            self.geometry_by_link = {hop: lane_segments(hop, grid) for hop in self.dispatch.hops}
        return hit_link(self.geometry_by_link, pos, min(6, grid[2] * 0.16))

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            return super().mouseMoveEvent(event)
        hop = self.link_at(event.position())
        point = self.point_at(event)
        if hop:
            text = f"{link_name(hop)} · {self.links.get(hop, 0):.2f} B/cycle"
        elif point:
            text = self.endpoint(point)
            if self.liquid and (change := self.levels.get(bank(self.chip, point))):
                text += "\n" + self.level_text(change)
            if self.show_memory:
                text += "\n" + tooltip(self.memory, self.chip, point)
            elif point in self.chip.bank:
                text += "\nGDDR reservations unavailable"
        else:
            QToolTip.hideText()
            return
        QToolTip.showText(event.globalPosition().toPoint(), text + "\nClick to follow", self)

    def paintEvent(self, event):
        self.memory_boundary = bool(self.liquid and self.dispatch and self.dispatch.residency)
        super().paintEvent(event)
        if not self.dispatch:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        grid = self.layout_grid()
        if self.liquid:
            paint_resident(p, grid, self.chip, self.levels, self.fluid)
            paint_liquid(p, grid, self.dispatch, self.cycle, self.fluid)
        else:
            for (noc, point), rate in self.terminals.items():
                radius = grid[2] * (0.065 + min(1, rate / DEFAULT_CAPACITY) * 0.09)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(NETWORKS[noc]))
                p.drawEllipse(junction(point, noc, grid), radius, radius)
            for hop, rate in self.links.items():
                level = min(1, rate / DEFAULT_CAPACITY)
                color = NETWORKS[hop.noc]
                segments = lane_segments(hop, grid, continuous=True)
                draw_lane(p, segments, color, 1 + level * 6, 125 + round(130 * level))
                draw_head(p, *segments[-1], grid[2], color, compact=True)
        if self.tracked_link:
            draw_lane(p, lane_segments(self.tracked_link, grid), BRIGHT, 1.3, 230)
        if self.selected in self.chip.bank:
            p.setPen(QPen(QColor(BRIGHT), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            x, y, pitch = grid
            for col, row in self.chip.channels[self.chip.bank[self.selected]]:
                p.drawRect(
                    round(x + (col + 0.1) * pitch),
                    round(y + (row + 0.1) * pitch),
                    round(0.8 * pitch),
                    round(0.8 * pitch),
                )
        p.end()

    def focus_name(self):
        if self.tracked_link:
            return link_name(self.tracked_link)
        if self.selected in self.chip.bank:
            return f"DRAM D{self.chip.bank[self.selected]}"
        return self.endpoint(self.selected) if self.selected else ""

    @staticmethod
    def level_text(change):
        kind = "Estimated deliveries" if change.estimated else "Observed resident bytes"
        return f"{kind}: {change.resident:,} B · {change.action} at {change.cycle:,}"

    def description(self):
        html = "<h4>TT-NPE · SIMULATED DEMAND</h4>"
        if self.show_memory:
            html += memory_html(self.memory, self.chip, self.selected)
        if not self.dispatch:
            return html + "Choose a saved dispatch or step to play."
        html += f"Dispatch cycle {int(self.cycle):,}"
        if self.index < len(self.dispatch.frames) and self.cycle < self.dispatch.end:
            frame = self.dispatch.frames[self.index]
            html += f" · timestep {frame['start_cycle']:,}–{frame['end_cycle'] - 1:,}"
        if self.liquid and self.dispatch.residency:
            html += "<h4>DATA RESIDENCY · ALL TRAFFIC</h4>"
            if self.selected:
                change = self.levels.get(bank(self.chip, self.selected))
                html += self.level_text(change) if change else "No data observed yet"
                if change and change.cb is not None:
                    html += f"<br>CB {change.cb} · {escape(change.proc)} · {change.size:,} B"
            else:
                total = sum(c.resident for k, c in self.levels.items() if isinstance(k, tuple))
                dram = sum(c.resident for k, c in self.levels.items() if isinstance(k, int))
                html += f"L1 across cores: {total:,} B<br>GDDR across channels: {dram:,} B"
            if self.dispatch.residency.estimated:
                html += "<p>Delivery estimate: missing addresses may count overwrites more than once.</p>"
            else:
                html += (
                    "<p>Observed ranges only. Unrecorded changes and initial data are unknown.</p>"
                )
        if name := self.focus_name():
            html += f'<p>Following {escape(name)} · <a href="clear:pin">Clear</a></p>'
            html += "Visible routes retain total demand on shared links."
        if self.tracked_link:
            html += f"<p>Link demand: {self.links.get(self.tracked_link, 0):.2f} B/cycle</p>"
        active = self.dispatch.active(self.index) if self.cycle < self.dispatch.end else []
        html += f"<h4>TRANSFERS IN TIMESTEP · {len(active)}</h4>"
        for packet in active[:12]:
            target = (
                self.endpoint(packet.targets[0])
                if len(packet.targets) == 1
                else f"{len(packet.targets)} receivers"
            )
            html += (
                f"<p>NoC {packet.noc} · {packet.size:,} B<br>{self.endpoint(packet.source)} → {target}"
                f"<br>Issued at tick {packet.issue:,}<br>Simulated cycles {packet.start:,}–{packet.end - 1:,}</p>"
            )
        if len(active) > 12:
            html += f"<p>+ {len(active) - 12} more</p>"
        return (
            html
            + "<p>Liquid motion illustrates transfer direction. Memory samples, when available, update at dispatch boundaries.</p>"
        )
