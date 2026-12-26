"""Operation list, scrubber and linked event inspector."""

import json
from bisect import bisect_right
from html import escape

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QPlainTextEdit,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QTabWidget,
    QTextBrowser,
    QToolTip,
    QWidget,
)

from .data import kernel_document, kernels, shape_text, short_op, size_text
from .style import (
    AMBER,
    BG,
    BLUE,
    BRIGHT,
    EDGE,
    ERROR,
    HOVER,
    MUTED,
    NETWORKS,
    SELECTED,
    SUB,
    TEAL,
    TEXT,
    font,
    icon,
    phase_color,
    tint,
)

LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
STACKS = {
    "noc": (("NoC 0", "NoC 1"), NETWORKS),
    "transfer": (("Read", "Write"), (TEAL, AMBER)),
}


class RunStatus(QPushButton):
    """Summarize the open run independently of any capture in progress."""

    def __init__(self):
        super().__init__()
        self.setObjectName("runStatus")
        self.setIconSize(QSize(12, 12))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def display(self, run):
        text, color, detail = self.summary(run)
        self.setEnabled(run is not None)
        self.setText(text)
        self.setIcon(icon("dot", color))
        self.setStyleSheet(f"color: {color}")
        self.setAccessibleDescription(detail)
        hint = escape(detail).replace("\n", "<br>")
        if run is not None:
            hint += "<br><br>Open Checks"
        self.setToolTip(f"<qt>{hint}</qt>")

    @staticmethod
    def summary(run):
        if run is None:
            return "No checks", SUB, "No run selected."
        meta = run.meta
        if meta.get("cancelled") or meta["status"] == "cancelled":
            return "Cancelled", SUB, "Capture cancelled. Results may be incomplete."
        if meta["status"] == "failed":
            return "Run failed", ERROR, meta.get("error") or "No failure reason recorded."
        if not run.checks:
            return "No checks", SUB, "No tensor checks were recorded for this run."

        total = len(run.checks)
        failed = [row for row in run.checks if not row["pass"]]
        text = f"{total - len(failed)}/{total} checks passed"
        if not failed:
            return text, TEAL, "All tensor checks passed against the CPU reference."

        first = failed[0]
        detail = f"First mismatch: step {first['step']} · {first['tensor']}"
        if first.get("reason"):
            detail += f"\n{first['reason']}"
        else:
            for key, label in (("max_abs", "Max absolute error"), ("relative_l2", "Relative L2")):
                if key in first:
                    detail += f"\n{label}: {first[key]:.4g}"
        return text, AMBER, detail


class EventDelegate(QStyledItemDelegate):
    ROW_HEIGHT = 50
    cycles = None
    step_starts = ()

    def sizeHint(self, option, index):
        return QSize(180, self.ROW_HEIGHT)

    def paint(self, p, option, index):
        number, event, modules = index.data(Qt.ItemDataRole.UserRole)
        active = option.state & QStyle.StateFlag.State_Selected
        hover = option.state & QStyle.StateFlag.State_MouseOver
        accent = phase_color(event["phase"])
        p.save()
        p.translate(option.rect.topLeft())
        width = option.rect.width()
        if active or hover:
            p.fillRect(0, 0, width, self.ROW_HEIGHT, QColor(SELECTED if active else HOVER))
        if active:
            p.fillRect(0, 0, 3, self.ROW_HEIGHT, QColor(BRIGHT))
        p.setFont(font(11, mono=True))
        p.setPen(QColor(BRIGHT if active else MUTED))
        p.drawText(QRectF(6, 0, 32, self.ROW_HEIGHT), RIGHT, str(number + 1).zfill(2))
        title_width = width - 67
        if number in self.step_starts:
            p.setFont(font(11, True))
            badge = f"Step {event['step']}"
            badge_width = p.fontMetrics().horizontalAdvance(badge) + 12
            title_width -= badge_width + 4
            p.setPen(QColor(BLUE))
            p.drawLine(3, 0, width, 0)
            p.drawText(QRectF(width - badge_width - 10, 4, badge_width, 20), RIGHT, badge)
        p.setFont(font(13, True))
        p.setPen(QColor(BRIGHT if active else TEXT))
        title = p.fontMetrics().elidedText(
            short_op(event["operation"]), Qt.TextElideMode.ElideRight, title_width
        )
        p.drawText(QRectF(50, 4, width - 62, 20), LEFT, title)
        p.setFont(font(11))
        source = modules or {"compiler_generated": "Generated", "unresolved": "Unresolved"}.get(
            event["attribution"], "—"
        )
        phase = {"forward": "FWD", "backward": "BWD"}.get(event["phase"], "—")
        prefix = str(event["step"])
        if self.cycles is not None:
            span = self.cycles[number]
            if span and span.duration is not None:
                prefix = f"{span.duration:,} cyc"
            else:
                prefix = "Incomplete" if span else "No timing"
                accent = AMBER
        text = f"{prefix}  {phase}"
        offset = max(106, 60 + p.fontMetrics().horizontalAdvance(text))
        p.setPen(QColor(accent))
        p.drawText(QRectF(50, 25, offset - 50, 19), LEFT, text)
        p.setPen(QColor(SUB if modules or active else MUTED))
        available = max(0, width - offset - 12)
        p.drawText(
            QRectF(offset, 25, available, 19),
            LEFT,
            p.fontMetrics().elidedText(source, Qt.TextElideMode.ElideRight, available),
        )
        p.setPen(QColor(EDGE))
        p.drawLine(48, self.ROW_HEIGHT - 1, width, self.ROW_HEIGHT - 1)
        p.restore()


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


def browser():
    view = QTextBrowser()
    view.setOpenLinks(False)
    view.document().setDocumentMargin(15)
    view.document().setDefaultStyleSheet(f"""
        body {{ color: {TEXT}; font-size:13px; }}
        h4 {{ color:{MUTED}; font-size:11px; margin:15px 0 5px; letter-spacing:1px; }}
        td {{ padding:3px 0; }}
        a {{ color:{TEXT}; text-decoration:underline; }}
        p {{ margin:5px 0; }}
        code {{ color:{SUB}; font-size:12px; }}
    """)
    return view


def update_in_place(view, html):
    """Keep the current section in view when expanding or collapsing a list."""
    bar = view.verticalScrollBar()
    offset = bar.value()
    view.setHtml(html)
    bar.setValue(offset)


def table(rows):
    return (
        '<table width="100%" cellspacing="0">'
        + "".join(
            f'<tr><td style="color:{SUB}">{escape(k)}</td><td align="right">{escape(str(v))}</td></tr>'
            for k, v in rows
        )
        + "</table>"
    )


def tensor_info(run, i):
    text = ""
    for tensor in run.tensors[i]:
        text += (
            f'<p><b>{escape(tensor.label)}</b> &nbsp; <span style="color:{SUB}">'
            f"{size_text(tensor.size())}</span></p><code>{shape_text(tensor.shape)}"
            f" &nbsp; {escape(tensor.dtype)}</code>"
        )
        if tensor.shape != tensor.padded:
            text += f"<br> Padded: {shape_text(tensor.padded)} · {size_text(tensor.size(True))}"
        text += f'<p style="color:{MUTED};margin-bottom:12px">{escape(tensor.placement)}</p>'
    return text or "<p>No tensor metadata in this record.</p>"


class Inspector(QTabWidget):
    inspect = Signal(object)

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(275)
        self.info, self.memory, self.kernel_list = browser(), browser(), browser()
        self.memory.anchorClicked.connect(self.toggle_addresses)
        self.raw = QPlainTextEdit()
        self.raw.setReadOnly(True)
        self.raw.setFont(font(12, mono=True))
        for page, title in zip(
            [self.info, self.memory, self.kernel_list, self.raw],
            ["Details", "Memory", "Kernels", "Raw"],
        ):
            self.addTab(page, title)
        self.kernel_list.anchorClicked.connect(
            lambda url: self.inspect.emit(self.docs[int(url.path())])
        )

    def toggle_addresses(self, url):
        if url.scheme() != "addresses":
            return
        self.addresses_expanded = not self.addresses_expanded
        update_in_place(self.memory, self.memory_html())

    def memory_html(self):
        html = self.memory_summary
        if self.active_buffers:
            action = "Hide" if self.addresses_expanded else "Show"
            html += f'<p><a href="addresses:toggle">{action} live addresses</a></p>'
            if self.addresses_expanded:
                for name, active in self.active_buffers.items():
                    html += f"<h4>{escape(name.upper())} · LIVE ADDRESSES</h4>" + table(
                        [(f"0x{b.address:08x}", size_text(b.size)) for b in active]
                    )
        return html + self.memory_tensors

    def display(self, run, i):
        self.addresses_expanded = False
        self.active_buffers = {}
        self.memory_summary = ""
        self.memory_tensors = ""
        if i is None:
            for page in (self.info, self.memory, self.kernel_list, self.raw):
                page.clear()
            return
        e = run.events[i]
        links = run.links[e["id"]]
        modules = ", ".join(run.modules[i]) or "—"
        details = [("Layer", modules), ("Step", e["step"]), ("Phase", e["phase"])]
        roles = {a["role"] for a in links if a.get("role")}
        if roles:
            details.append(("Gradient", ", ".join(sorted(roles)).replace("_", " ")))
        if run.cpu:
            details.append(("Host time", f"{e['host_ns'] / 1000:,.2f} µs"))
        else:
            details.append(("Dispatch", e.get("dispatch_id", "—")))
            if len(run.devices) > 1:
                details.append(("Device", e.get("device", "—")))
            span = run.cycles[i]
            if span:
                details.extend(
                    [
                        ("Start cycle", f"{span.start:,}"),
                        ("End cycle", f"{span.end:,}" if span.end is not None else "—"),
                        ("Simulated cycles", f"{span.duration:,}" if span.end else "Incomplete"),
                    ]
                )
            elif any(run.cycles):
                details.append(("Simulated cycles", "Unavailable"))
            details.extend(
                [
                    (
                        "Program cache",
                        {True: "Hit", False: "Miss"}.get(e.get("program_cache_hit"), "—"),
                    ),
                    (
                        "Recorded cores",
                        e.get("recorded_cores") or e.get("core_count") or "Unavailable",
                    ),
                    ("NoC transfers", e.get("noc_transfers", "Unavailable")),
                ]
            )
        info = f"<h4>OPERATION   ·   {i + 1:02}</h4><p><b>{escape(e['operation'])}</b></p>"
        info += table(details)
        stats = run.stats.rows[i]
        work = stats["ops"]
        category = "Unknown" if work is None else "Arithmetic" if work else "Layout / movement"
        performance = [("Work estimate", category)]
        for key, title, unit in (
            ("mops", "Logical compute", " MOp"),
            ("ops_per_cycle", "Throughput", " Op/cycle"),
            ("ops_per_byte", "Intensity", " Op/B"),
            ("padding_pct", "Padding overhead", "%"),
            ("core_pct", "Core participation", "%"),
        ):
            if stats[key] is not None:
                performance.append((title, f"{stats[key]:,.4g}{unit}"))
        if stats["gap_cycles"] is not None:
            performance.append(("Preceding gap", f"{stats['gap_cycles']:,} cycles"))
        if stats["payload_bytes"] is not None:
            performance.extend(
                [
                    ("NoC reads", size_text(stats["read_bytes"])),
                    ("NoC writes", size_text(stats["write_bytes"])),
                    ("Total payload", size_text(stats["payload_bytes"])),
                ]
            )
        info += "<h4>PERFORMANCE</h4>" + table(performance)
        if e.get("reason"):
            info += f'<p style="color:{SUB}">{escape(e["reason"])}</p>'
        tensors = tensor_info(run, i)
        self.info.setHtml(info + "<h4>TENSORS</h4>" + tensors)
        memory = "<h4>BUFFER TRACKING</h4>"
        now = e.get("tracy_ns")
        for name, pool in run.pools.items():
            active = pool.active(now)
            memory += f"<p><b>{escape(name)}</b></p>" + table(
                [
                    ("Live at dispatch", size_text(pool.live(now))),
                    ("Peak across run", size_text(pool.peak)),
                    ("Active buffers", str(len(active)) if now is not None else "—"),
                ]
            )
            if active:
                self.active_buffers[name] = active
        if not run.cpu:
            for pool in ("L1", "DRAM"):
                if not any(n.endswith(" " + pool) for n in run.pools):
                    memory += f"<p>{pool} allocations unavailable</p>"
        else:
            memory += "<p>CPU allocations unavailable.</p>"
        memory += "<h4>TENSOR FOOTPRINT · ESTIMATE</h4>" + table(
            [
                ("Logical", size_text(run.volume(i))),
                ("Padded", size_text(run.volume(i, True))),
            ]
        )
        self.memory_summary = memory
        self.memory_tensors = tensors
        self.memory.setHtml(self.memory_html())
        self.docs = []
        html = ""
        for kind, kernel in kernels(e):
            doc = kernel_document(kind, kernel)
            self.docs.append(doc)
            html += (
                f"<h4>{kind.upper()}</h4><code>{escape(kernel.get('name', ''))}</code>"
                f'<p><a href="{len(self.docs) - 1}">{escape(doc.path)}</a></p>'
            )
            if kernel.get("math_fidelity"):
                html += f"<p>{escape(kernel['math_fidelity'])}</p>"
        self.kernel_list.setHtml(html or "<p>No kernel records</p>")
        context = {
            "experiment": run.meta["experiment"],
            "backward": run.meta.get("backward", "native"),
        }
        self.raw.setPlainText(json.dumps({"event": e, "links": links, "run": context}, indent=2))
