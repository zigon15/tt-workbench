"""Timeline charts, axes and selection totals."""

from bisect import bisect_right
from itertools import pairwise

from PySide6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QBoxLayout,
    QPushButton,
    QScrollArea,
    QSplitter,
    QToolTip,
    QWidget,
)

from tt_explorer.analysis.operations import short_op, size_text
from tt_explorer.ui.controls import MetricLabel, MetricSelector, box, label
from tt_explorer.ui.formatting import link_name, rate_text
from tt_explorer.ui.help import help_button
from tt_explorer.ui.style import (
    AMBER,
    BG,
    BLUE,
    BRIGHT,
    EDGE,
    MUTED,
    NETWORKS,
    TEAL,
    font,
    phase_color,
    tint,
)
from tt_explorer.views.performance import TimelineSummary

LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


STACKS = {
    "noc": (("NoC 0", "NoC 1"), NETWORKS),
    "transfer": (("Read", "Write"), (TEAL, AMBER)),
}


CHARTS = {
    "cycles": "Duration",
    "gap_cycles": "Gap",
    "ops_per_cycle": "Throughput",
    "ops_per_byte": "Intensity",
    "padding_pct": "Padding",
    "live_bytes": "Footprint",
    "busiest_link_bpt": "Busiest link",
    "compute": "Compute",
    "transfer": "Transfer",
    "utilization": "Core use",
    "noc": "NoC rate",
    "noc-link": "NoC rate",
}


class Timeline(QWidget):
    """Dispatch metrics by execution order or by recorded kernel interval."""

    scrub = Signal(int)
    STEP_HEIGHT = 22

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(95)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.indices = []
        self.current = -1
        self.link_history = {}
        self.cycles = []
        self.show_axis = True
        self.show_steps = True

    def set_axes(self, top, bottom):
        self.show_steps, self.show_axis = top, bottom
        self.setMinimumHeight(60 + (self.STEP_HEIGHT if top else 0) + (30 if bottom else 0))

    def set_axis(self, cycles):
        """Keep original row positions even when a dispatch has no recorded start."""
        self.cycles = cycles
        self.step_starts = []
        previous = None
        for pos, i in enumerate(self.indices):
            if cycles and not cycles[pos]:
                continue
            step = self.run.events[i]["step"]
            if not self.step_starts or step != previous:
                self.step_starts.append(pos)
                previous = step
        if cycles:
            self.timed = [pos for pos, span in enumerate(cycles) if span]
            self.starts = [cycles[pos].start for pos in self.timed]
            self.first = self.starts[0]
            self.last = max(span.end or span.start for span in cycles if span)
        visible = (
            value
            for pos, value in enumerate(self.values)
            if value is not None and (not cycles or (cycles[pos] and cycles[pos].end is not None))
        )
        peak = max(visible, default=None)
        self.has_values = peak is not None
        self.maximum = 100 if self.series == "utilization" else peak or 0
        self.update()

    def interval(self, pos, area):
        if not self.cycles:
            width = area.width() / len(self.indices)
            return area.left() + pos * width, width
        span = self.cycles[pos]
        scale = area.width() / (self.last - self.first)
        return area.left() + (span.start - self.first) * scale, (span.duration or 0) * scale

    def configure(self, run, indices, series):
        self.run, self.indices, self.series = run, indices, series
        self.is_rate = str(series).startswith("noc")
        self.segments = []
        self.details = []
        self.values = []
        if not indices:
            self.update()
            return
        pool = run.pools.get(series)
        if series in (
            "cycles",
            "gap_cycles",
            "ops_per_cycle",
            "ops_per_byte",
            "padding_pct",
            "live_bytes",
        ):
            self.values = [run.stats.rows[i][series] for i in indices]
            self.details = [""] * len(indices)
        elif series == "busiest_link_bpt":
            for i in indices:
                links = run.stats.links(i)
                self.values.append(links[0]["bytes_per_tick"] if links else None)
                self.details.append(
                    f"NoC {links[0]['noc']} · {links[0]['from']} → {links[0]['to']}"
                    if links
                    else ""
                )
        elif series == "compute":
            for i in indices:
                ops = run.stats.rows[i]["ops"]
                self.values.append(run.stats.rows[i]["mops"])
                self.details.append(f"{ops:,} ops · estimate" if ops is not None else "")
        elif self.is_rate or series in ("transfer", "utilization"):
            for i in indices:
                row = run.stats.rows[i]
                ticks = row["noc_ticks"]
                if series == "utilization":
                    self.values.append(row["core_pct"])
                    self.details.append(
                        f"{row['active_cores']} / {row['total_cores']} Tensix cores"
                        if row["total_cores"]
                        else ""
                    )
                elif series in STACKS:
                    parts = None
                    if series == "transfer":
                        if row["payload_bytes"] is not None:
                            parts = row["read_bytes"], row["write_bytes"]
                    elif ticks:
                        parts = row["noc0_bytes_per_tick"], row["noc1_bytes_per_tick"]
                    self.segments.append(parts)
                    self.values.append(sum(parts) if parts else None)
                elif ticks and i in self.link_history:
                    self.values.append(self.link_history[i] / ticks)
                else:
                    self.values.append(None)
        elif pool:
            self.values = [pool.live(run.events[i].get("tracy_ns")) for i in indices]
        else:
            self.values = [run.volume(i, series == "padded") for i in indices]
        self.update()

    def display_value(self, value):
        if value is None:
            return "Unavailable"
        if self.series == "compute":
            return f"{value:.3g} MOp"
        if self.series in ("utilization", "padding_pct"):
            return f"{value:.3g}%"
        if self.series in ("cycles", "gap_cycles"):
            return f"{value:,.0f} cy"
        if self.series == "ops_per_cycle":
            return f"{value:.3g} Op/cy"
        if self.series == "ops_per_byte":
            return f"{value:.3g} Op/B"
        if self.is_rate or self.series == "busiest_link_bpt":
            if value >= 1000:
                return f"{value / 1000:.2g}k B/t"
            return f"{value:.3g} B/t"
        return size_text(value)

    def plot(self):
        top = 13 + (self.STEP_HEIGHT if self.show_steps else 0)
        bottom = 39 if self.show_axis else 9
        return QRectF(75, top, self.width() - 92, self.height() - top - bottom)

    def step_ranges(self, area):
        starts = [self.interval(pos, area)[0] for pos in self.step_starts]
        return zip(self.step_starts, starts, starts[1:] + [area.right()])

    def draw_steps(self, p, area, bottom):
        p.setFont(font(11, True))
        for pos, x, right in self.step_ranges(area):
            p.setPen(QPen(tint(BLUE, 205), 1.5, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(x, area.top() - 5), QPointF(x, bottom))
            if not self.show_steps:
                continue
            i = self.indices[pos]
            step = self.run.events[i]["step"]
            width = max(0, right - x - 3)
            p.fillRect(QRectF(x, 4, width, self.STEP_HEIGHT), tint(BLUE, 27))
            p.fillRect(QRectF(x, 4, 3, self.STEP_HEIGHT), QColor(BLUE))
            p.setPen(QColor(BLUE))
            text = f"Step {step}"
            full = f"{text}   ·   #{i + 1}"
            if self.cycles:
                full += f"   ·   {self.cycles[pos].start:,} cyc"
            if p.fontMetrics().horizontalAdvance(full) + 16 <= width:
                text = full
            if p.fontMetrics().horizontalAdvance(text) + 12 <= width:
                p.drawText(QRectF(x + 9, 4, width - 10, self.STEP_HEIGHT), LEFT, text)

    def pointer(self, event):
        area = self.plot()
        x = event.position().x()
        if self.show_steps and 4 <= event.position().y() <= 4 + self.STEP_HEIGHT:
            return next(
                (pos for pos, left, right in self.step_ranges(area) if left <= x < right), None
            )
        fraction = (x - area.left()) / area.width()
        if not self.cycles:
            return max(0, min(len(self.indices) - 1, int(fraction * len(self.indices))))
        tick = self.first + fraction * (self.last - self.first)
        index = bisect_right(self.starts, tick) - 1
        if index >= 0:
            pos = self.timed[index]
            end = self.cycles[pos].end
            if end is not None and tick <= end:
                return pos
        # In gaps only the narrow markers for incomplete records are selectable.
        for j in (index, index + 1):
            if 0 <= j < len(self.timed):
                pos = self.timed[j]
                if self.cycles[pos].end is None and abs(x - self.interval(pos, area)[0]) <= 3:
                    return pos
        return None

    def mousePressEvent(self, event):
        if self.indices and event.button() == Qt.MouseButton.LeftButton:
            pos = self.pointer(event)
            if pos is not None:
                self.scrub.emit(pos)

    def mouseMoveEvent(self, event):
        if not self.indices:
            return
        pos = self.pointer(event)
        if pos is None:
            QToolTip.hideText()
        elif event.buttons() & Qt.MouseButton.LeftButton:
            self.scrub.emit(pos)
        else:
            i = self.indices[pos]
            op = self.run.events[i]
            text = f"Step {op['step']}   ·   #{i + 1}   {short_op(op['operation'])}"
            text += f"   ·   {self.display_value(self.values[pos])}"
            if self.cycles:
                span = self.cycles[pos]
                text += f"\nStart {span.start:,}"
                if span.end is None:
                    text += " · Incomplete timing"
                else:
                    text += f" · End {span.end:,} · {span.duration:,} simulated cycles"
            if self.segments and self.segments[pos]:
                for name, value in zip(STACKS[self.series][0], self.segments[pos]):
                    text += f"\n{name}: {self.display_value(value)}"
            if self.details and self.details[pos]:
                text += f"\n{self.details[pos]}"
            QToolTip.showText(event.globalPosition().toPoint(), text, self)

    def cycle_labels(self, p, area):
        p.setPen(QColor(MUTED))
        width = p.fontMetrics().horizontalAdvance(f"{self.last:,}") + 16
        divisions = min(10, max(1, int(area.width() / (1.5 * width))), self.last - self.first)
        for j in range(divisions + 1):
            tick = self.first + (self.last - self.first) * j // divisions
            x = area.left() + (tick - self.first) / (self.last - self.first) * area.width()
            left = max(area.left(), min(x - width / 2, area.right() - width))
            align = LEFT if j == 0 else RIGHT if j == divisions else Qt.AlignmentFlag.AlignCenter
            p.drawText(QRectF(left, area.bottom() + 18, width, 18), align, f"{tick:,}")

    def paintEvent(self, event):
        if not self.indices:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = self.plot()
        marker_bottom = area.bottom() + (17 if self.show_axis else 0)
        p.setFont(font(10, mono=True))
        for fraction in (0, 0.5, 1):
            y = area.bottom() - fraction * area.height()
            p.setPen(QColor(EDGE))
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(1, y - 9, 65, 18), RIGHT, self.display_value(self.maximum * fraction))
        if not self.has_values:
            p.drawText(area, Qt.AlignmentFlag.AlignCenter, "No measurements for this selection")
        line = QPainterPath()
        group = None
        for pos, i in enumerate(self.indices):
            if self.cycles and not self.cycles[pos]:
                continue
            e = self.run.events[i]
            x, dx = self.interval(pos, area)
            if self.cycles and self.cycles[pos].end is None:
                p.setPen(QPen(QColor(AMBER), 2, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(x, area.top()), QPointF(x, marker_bottom))
                continue
            val = self.values[pos]
            if self.segments and val is not None:
                bottom = area.bottom()
                for amount, color in zip(self.segments[pos], STACKS[self.series][1]):
                    height = area.height() * amount / (self.maximum or 1)
                    bottom -= height
                    p.fillRect(QRectF(x, bottom, dx - min(1, dx * 0.1), height), QColor(color))
            elif self.details and val is not None:
                height = area.height() * val / (self.maximum or 1)
                p.fillRect(
                    QRectF(x, area.bottom() - height, dx - min(1, dx * 0.1), height),
                    QColor(AMBER if self.series == "compute" else TEAL),
                )
            elif val is not None:
                y = area.bottom() - area.height() * val / (self.maximum or 1)
                if self.cycles or pos == 0 or self.values[pos - 1] is None:
                    line.moveTo(x, area.bottom())
                line.lineTo(x, y)
                line.lineTo(x + dx, y)
                if self.cycles or pos == len(self.indices) - 1 or self.values[pos + 1] is None:
                    line.lineTo(x + dx, area.bottom())
            if not self.show_axis:
                continue
            accent = phase_color(e["phase"])
            p.fillRect(
                QRectF(x, area.bottom() + 8, max(1, dx - 1), 9),
                QColor(BRIGHT) if self.current == pos else tint(accent, 155),
            )
            key = e["step"], e["phase"]
            if not self.cycles and key != group:
                group = key
                p.setPen(QColor(accent))
                text = (e["phase"] or "other").title()
                p.drawText(QRectF(x, area.bottom() + 18, area.right() - x, 18), LEFT, text)
        if not self.segments and not self.details:
            color = BRIGHT if self.series == "noc-link" else BLUE
            fade = QLinearGradient(0, area.top(), 0, area.bottom())
            fade.setColorAt(0, tint(color, 65))
            fade.setColorAt(1, tint(color, 6))
            p.fillPath(line, fade)
            p.setPen(QPen(QColor(color), 1.45))
            p.drawPath(line)
        if self.cycles and self.show_axis:
            self.cycle_labels(p, area)
        self.draw_steps(p, area, marker_bottom)
        if 0 <= self.current < len(self.indices) and (not self.cycles or self.cycles[self.current]):
            x, dx = self.interval(self.current, area)
            x += dx / 2
            p.setPen(QPen(QColor(BRIGHT), 1.6))
            if dx:
                p.drawLine(QPointF(x, area.top() - 4), QPointF(x, marker_bottom))
            else:
                p.drawEllipse(QPointF(x, marker_bottom - 5), 4, 4)
            val = self.values[self.current]
            if dx and val is not None:
                y = area.bottom() - area.height() * val / (self.maximum or 1)
                p.setBrush(QColor(BG))
                p.drawEllipse(QPointF(x, y), 4, 4)
        p.end()


class TimelinePanel(QSplitter):
    size_changed = Signal()
    axis_changed = Signal(object)

    def chart_topic(self):
        if len(self.series.keys) > 1:
            return "metrics"
        key = self.series.currentData()
        return key if key in CHARTS else "memory"

    def __init__(self, selection, prefer_cycles=True):
        super().__init__(Qt.Orientation.Horizontal)
        self.selection = selection
        self.prefer_cycles = prefer_cycles
        self.clock = selection.clock
        w, col = box(True)
        w.setMinimumWidth(280)
        self.timeline_header, header = box(margin=9, spacing=6)
        controls, row = box(spacing=10)
        header.addWidget(controls, 0, Qt.AlignmentFlag.AlignLeft)
        self.plot_name = label("Memory", "heading")
        row.addWidget(self.plot_name)
        row.addWidget(help_button(self.chart_topic, "Timeline"))
        self.series = MetricSelector()
        self.series.changed.connect(self.set_series)
        row.addWidget(self.series)
        axes, buttons = box()
        self.steps_button = QPushButton("Steps")
        self.cycles_button = QPushButton("Cycles")
        self.steps_button.setToolTip("Give every operation the same width in execution order")
        for control in (self.steps_button, self.cycles_button):
            control.setObjectName(control.text().lower())
            control.setCheckable(True)
            control.setAutoExclusive(True)
            control.setCursor(Qt.CursorShape.PointingHandCursor)
            control.clicked.connect(self.choose_axis)
            buttons.addWidget(control)
        row.addWidget(axes)
        details, values = box(spacing=10)
        header.addWidget(details, 1)
        self.memory_value = MetricLabel()
        values.addWidget(self.memory_value, 1)
        self.order_caption = label("", "caption")
        values.addWidget(self.order_caption)
        self.timeline_header.installEventFilter(self)
        self.timeline = Timeline()
        self.timeline.scrub.connect(self.selection.seek)
        self.charts = []
        self.chart_scroll = QScrollArea()
        self.chart_scroll.setMinimumHeight(98)
        self.chart_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.chart_scroll.setWidgetResizable(True)
        self.chart_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content, self.chart_column = box(True)
        self.chart_scroll.setWidget(content)
        col.addWidget(self.timeline_header)
        col.addWidget(self.chart_scroll, 1)
        self.timeline_summary = TimelineSummary()
        self.setHandleWidth(1)
        self.setChildrenCollapsible(False)
        self.addWidget(w)
        self.addWidget(self.timeline_summary)
        self.setStretchFactor(0, 1)
        self.setSizes([1080, 270])

    def eventFilter(self, obj, event):
        if obj is self.timeline_header and event.type() == QEvent.Type.Resize:
            self.wrap_timeline(event.size().width())
        return super().eventFilter(obj, event)

    def wrap_timeline(self, width):
        # The divider can leave the toolbar narrow even in a wide window.
        self.plot_name.setVisible(width >= 510)
        self.series.setFixedWidth(min(215, max(100, width - 180)))
        direction = QBoxLayout.Direction
        self.timeline_header.layout().setDirection(
            direction.TopToBottom if width < 710 else direction.LeftToRight
        )

    def choose_axis(self):
        self.prefer_cycles = self.cycles_button.isChecked()
        self.update_axis()
        self.chart_label()

    def update_axis(self):
        spans = [self.selection.run.cycles[i] for i in self.selection.indices]
        timed = [span for span in spans if span]
        missing = sum(not span or span.end is None for span in spans)
        reason = ""
        if missing == len(spans):
            reason = "No complete TT-Metal kernel timing for this selection"
        elif len({self.selection.run.events[i].get("device") for i in self.selection.indices}) > 1:
            reason = "Choose operations from one device to use its cycle counter"
        elif any((a.end or a.start) > b.start for a, b in pairwise(timed)):
            reason = "Overlapping or out-of-order dispatches cannot share this cycle axis"
        active = self.prefer_cycles and not reason
        self.cycles_button.setEnabled(not reason)
        self.cycles_button.setToolTip(
            reason or "Simulated cycles since reset · width = kernel span"
        )
        (self.cycles_button if active else self.steps_button).setChecked(True)
        self.order_caption.setText(f"{missing} INCOMPLETE" if active and missing else "")
        self.order_caption.setVisible(bool(self.order_caption.text()))
        self.axis_changed.emit(self.selection.run.cycles if active else None)
        for chart, _ in self.charts:
            chart.set_axis(spans if active else [])

    def build_charts(self, keys):
        while self.chart_column.count():
            widget = self.chart_column.takeAt(0).widget()
            if widget is not self.timeline:
                widget.hide()
                widget.deleteLater()
        self.charts.clear()
        multi = len(keys) > 1
        self.plot_name.setText("Timeline" if multi else CHARTS.get(keys[0], "Memory"))
        for n, key in enumerate(keys):
            chart = self.timeline if n == 0 else Timeline()
            chart.set_axes(top=n == 0, bottom=n == len(keys) - 1 or len(keys) > 3)
            if n:
                chart.scrub.connect(self.selection.seek)
                chart.current = self.timeline.current
            value = self.memory_value
            if multi:
                head, row = box(spacing=10)
                row.setContentsMargins(12, 3, 12, 0)
                row.addWidget(label(self.series.itemText(self.series.findData(key)), "metric"))
                row.addWidget(help_button(key if key in CHARTS else "memory", "Timeline"))
                value = MetricLabel()
                row.addWidget(value, 1)
                self.chart_column.addWidget(head)
            self.chart_column.addWidget(chart, chart.minimumHeight())
            self.charts.append((chart, value))
        self.size_changed.emit()

    def set_series(self):
        keys = self.series.keys or [None]
        if [chart.series for chart, _ in self.charts] != keys:
            self.build_charts(keys)
        for (chart, _), key in zip(self.charts, keys):
            chart.link_history = self.timeline.link_history
            chart.configure(self.selection.run, self.selection.indices, key)
        self.update_axis()
        self.chart_label()

    def chart_label(self):
        pos = self.timeline.current
        if len(self.charts) > 1:
            text = ""
            if 0 <= pos < len(self.selection.indices):
                i = self.selection.indices[pos]
                text = f"#{i + 1}   {short_op(self.selection.run.events[i]['operation'])}"
                if self.timeline.cycles:
                    span = self.timeline.cycles[pos]
                    if span and span.duration is not None:
                        text += f"   ·   {span.duration:,} cycles"
                    else:
                        text += "   ·   Incomplete timing"
            self.memory_value.display(text)
        for chart, value in self.charts:
            self.metric_value(chart, value, pos)

    def metric_value(self, chart, label, pos):
        if not 0 <= pos < len(self.selection.indices):
            label.display("")
            return
        pool = self.selection.run.pools.get(chart.series)
        if chart.details:
            current = chart.display_value(chart.values[pos])
            detail = chart.details[pos]
            label.display(f"{current}   ·   {detail}" if detail else current, current)
            return
        if chart.segments:
            names, colors = STACKS[chart.series]
            values = chart.segments[pos] or (None, None)
            fmt = rate_text if chart.is_rate else size_text
            legend = " &nbsp; ".join(
                f"<span style='color:{color}'>■ {name} &nbsp; {fmt(amount)}</span>"
                for name, amount, color in zip(names, values, colors)
            )
            total = (
                rate_text(chart.values[pos], self.clock or self.selection.run.clock)
                if chart.is_rate
                else size_text(chart.values[pos])
            )
            label.display(
                f"{legend} &nbsp; · &nbsp; Total {total}", fmt(chart.values[pos]), rich=True
            )
            return
        if chart.is_rate:
            current = rate_text(chart.values[pos], self.clock or self.selection.run.clock)
            label.display(f"{current}    /    Dispatch average", rate_text(chart.values[pos]))
            return
        current = size_text(chart.values[pos])
        legend = (
            f"Tracked peak  {size_text(pool.peak)}" if pool else "Estimated I/O · includes views"
        )
        label.display(f"{current}    /    {legend}", current)

    def load_run(self, r):
        self.timeline.link_history = {}
        transfers = any(g.transfers for g in r.matched_traffic)
        rates = any(g.transfers and g.ticks for g in r.matched_traffic)
        cycles = any(span and span.duration is not None for span in r.cycles)
        no_traffic = "No recorded NoC transfers. Use Full capture to collect traffic."
        no_rate = (
            "No complete NoC kernel timing for payload transfers." if transfers else no_traffic
        )
        no_cycles = "No complete device timings. Use Benchmark or Full capture."

        def add(label, key, available, reason):
            self.series.addItem(label, key)
            if not available:
                item = self.series.model().item(self.series.count() - 1)
                item.setToolTip(reason)
                item.setEnabled(False)

        with QSignalBlocker(self.series):
            self.series.clear()
            for name in r.pools:
                self.series.addItem(f"{name}  ·  live", name)
            self.series.addItem("Logical tensor bytes", "logical")
            if not r.cpu:
                self.series.addItem("Padded tensor bytes", "padded")
            self.series.addItem("Compute · MOp", "compute")
            if not r.cpu:
                add("Data transfer · bytes", "transfer", transfers, no_traffic)
                add(
                    "Core utilization · %",
                    "utilization",
                    r.matched_traffic,
                    "No recorded core activity.",
                )
                add("NoCs · payload rate", "noc", rates, no_rate)
                add("Duration · cycles", "cycles", cycles, no_cycles)
                add("Throughput · Op/cycle", "ops_per_cycle", cycles, no_cycles)
                add("Dispatch gap · cycles", "gap_cycles", cycles, no_cycles)
                add("Intensity · Op/byte", "ops_per_byte", transfers, no_traffic)
                add("Busiest link · B/tick", "busiest_link_bpt", rates, no_rate)
                self.series.addItem("Padding overhead · %", "padding_pct")
            add("Tracked live bytes", "live_bytes", r.pools, "No recorded memory allocations.")
            defaults = ["compute", "transfer"] if transfers else ["compute"]
            self.series.select(["noc", *defaults] if rates else defaults)

    def follow_link(self, link, history):
        self.timeline.link_history = history if link else {}
        with QSignalBlocker(self.series):
            old = self.series.findData("noc-link")
            keys = [k for k in self.series.keys if k != "noc-link"]
            if old >= 0:
                self.series.removeItem(old)
            if link:
                self.series.addItem(link_name(link), "noc-link")
                if len(self.series.keys) == 1:
                    keys.clear()
                keys.insert(0, "noc-link")
        if old >= 0 or link:
            self.series.select(keys or ["compute"])

    def release_run(self):
        for chart, _ in self.charts:
            chart.configure(None, [], chart.series)
            chart.set_axis([])
            chart.link_history = {}

    def set_position(self, row):
        for chart, _ in self.charts:
            chart.current = row
            chart.update()
        self.chart_label()

    def show_selection(self):
        self.timeline_summary.display(self.selection.run, self.selection.indices)
        self.set_series()
