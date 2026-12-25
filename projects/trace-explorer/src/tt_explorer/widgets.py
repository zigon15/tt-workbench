"""Operation list, scrubber and linked event inspector."""

import json
from html import escape

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QPlainTextEdit,
    QStyle,
    QStyledItemDelegate,
    QTabWidget,
    QTextBrowser,
    QToolTip,
    QWidget,
)

from .data import kernel_document, kernels, shape_text, short_op, size_text
from .style import (
    BG,
    BLUE,
    BRIGHT,
    EDGE,
    HOVER,
    MUTED,
    NETWORKS,
    SELECTED,
    SUB,
    TEXT,
    font,
    phase_color,
    tint,
)

LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


class EventDelegate(QStyledItemDelegate):
    ROW_HEIGHT = 50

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
        p.setFont(font(13, True))
        p.setPen(QColor(BRIGHT if active else TEXT))
        title = p.fontMetrics().elidedText(
            short_op(event["operation"]), Qt.TextElideMode.ElideRight, width - 67
        )
        p.drawText(QRectF(50, 4, width - 62, 20), LEFT, title)
        p.setFont(font(11))
        source = modules or {"compiler_generated": "Generated", "unresolved": "Unresolved"}.get(
            event["attribution"], "—"
        )
        phase = {"forward": "FWD", "backward": "BWD"}.get(event["phase"], "—")
        p.setPen(QColor(accent))
        p.drawText(QRectF(50, 25, 55, 19), LEFT, f"{event['step']}  {phase}")
        p.setPen(QColor(SUB if modules or active else MUTED))
        p.drawText(
            QRectF(106, 25, width - 118, 19),
            LEFT,
            p.fontMetrics().elidedText(source, Qt.TextElideMode.ElideRight, width - 118),
        )
        p.setPen(QColor(EDGE))
        p.drawLine(48, self.ROW_HEIGHT - 1, width, self.ROW_HEIGHT - 1)
        p.restore()


class Timeline(QWidget):
    """Equal-width dispatch index. Tracking is sampled at the raw Tracy timestamps."""

    scrub = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(95)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.indices = []
        self.current = -1
        self.link_history = {}

    def configure(self, run, indices, series):
        self.run, self.indices, self.series = run, indices, series
        self.is_rate = str(series).startswith("noc")
        self.values = []
        if not indices:
            self.update()
            return
        pool = run.pools.get(series)
        if self.is_rate:
            for i in indices:
                event = run.events[i]
                group = run.traffic.get((event.get("device"), event.get("dispatch_id")))
                if group and group.ticks and (series != "noc-link" or i in self.link_history):
                    size = (
                        self.link_history[i]
                        if series == "noc-link"
                        else sum(
                            t.size for t in group.transfers if series in ("noc", f"noc{t.noc}")
                        )
                    )
                    self.values.append(size / group.ticks)
                else:
                    self.values.append(None)
        elif pool:
            self.values = [pool.live(run.events[i].get("tracy_ns")) for i in indices]
        else:
            self.values = [run.volume(i, series == "padded") for i in indices]
        self.maximum = max((x for x in self.values if x is not None), default=0)
        self.update()

    def display_value(self, value):
        if self.is_rate and value is not None:
            if value >= 1000:
                return f"{value / 1000:.2g}k B/t"
            return f"{value:.3g} B/t"
        return size_text(value)

    def plot(self):
        return QRectF(75, 13, self.width() - 92, self.height() - 52)

    def pointer(self, event):
        area = self.plot()
        return max(
            0,
            min(
                len(self.indices) - 1,
                int((event.position().x() - area.left()) / area.width() * len(self.indices)),
            ),
        )

    def mousePressEvent(self, event):
        if self.indices and event.button() == Qt.MouseButton.LeftButton:
            self.scrub.emit(self.pointer(event))

    def mouseMoveEvent(self, event):
        if not self.indices:
            return
        pos = self.pointer(event)
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.scrub.emit(pos)
        else:
            i = self.indices[pos]
            op = self.run.events[i]
            text = f"#{i + 1}   {short_op(op['operation'])}   ·   {self.display_value(self.values[pos])}"
            QToolTip.showText(event.globalPosition().toPoint(), text, self)

    def paintEvent(self, event):
        if not self.indices:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = self.plot()
        dx = area.width() / len(self.indices)
        p.setFont(font(10, mono=True))
        for fraction in (0, 0.5, 1):
            y = area.bottom() - fraction * area.height()
            p.setPen(QColor(EDGE))
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(1, y - 9, 65, 18), RIGHT, self.display_value(self.maximum * fraction))
        if all(v is None for v in self.values):
            p.drawText(area, Qt.AlignmentFlag.AlignCenter, "No measurements for this selection")
        line = QPainterPath()
        group = None
        for pos, i in enumerate(self.indices):
            e = self.run.events[i]
            x = area.left() + pos * dx
            val = self.values[pos]
            if val is not None:
                y = area.bottom() - area.height() * val / (self.maximum or 1)
                if pos == 0 or self.values[pos - 1] is None:
                    line.moveTo(x, area.bottom())
                line.lineTo(x, y)
                line.lineTo(x + dx, y)
                if pos == len(self.indices) - 1 or self.values[pos + 1] is None:
                    line.lineTo(x + dx, area.bottom())
            accent = phase_color(e["phase"])
            p.fillRect(
                QRectF(x, area.bottom() + 8, max(1, dx - 1), 9),
                QColor(BRIGHT) if self.current == pos else tint(accent, 155),
            )
            key = e["step"], e["phase"]
            if key != group:
                group = key
                p.setPen(QColor(accent))
                text = f"{e['step']}  {(e['phase'] or 'other').title()}"
                p.drawText(QRectF(x, area.bottom() + 18, area.right() - x, 18), LEFT, text)
        color = {"noc0": NETWORKS[0], "noc1": NETWORKS[1], "noc-link": BRIGHT, "noc": SUB}.get(
            self.series, BLUE
        )
        fade = QLinearGradient(0, area.top(), 0, area.bottom())
        fade.setColorAt(0, tint(color, 65))
        fade.setColorAt(1, tint(color, 6))
        p.fillPath(line, fade)
        p.setPen(QPen(QColor(color), 1.45))
        p.drawPath(line)
        if 0 <= self.current < len(self.indices):
            x = area.left() + (self.current + 0.5) * dx
            p.setPen(QPen(QColor(BRIGHT), 1.6))
            p.drawLine(QPointF(x, area.top() - 4), QPointF(x, area.bottom() + 17))
            val = self.values[self.current]
            if val is not None:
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
