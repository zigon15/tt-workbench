"""Operation list, scrubber and linked event inspector."""

import json
from html import escape

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTextBrowser,
)

from .data import kernel_document, kernels, shape_text, size_text
from .style import (
    AMBER,
    ERROR,
    MUTED,
    SUB,
    TEAL,
    TEXT,
    font,
    icon,
)

LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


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
