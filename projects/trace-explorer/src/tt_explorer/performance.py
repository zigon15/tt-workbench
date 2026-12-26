"""Filter-aware performance groups linked to the workspace selection."""

from html import escape
from pathlib import Path
from typing import ClassVar

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tt_trace.traffic import DEFAULT_CAPACITY

from .data import Run, short_op, size_text
from .export import export_run
from .help import help_button
from .style import AMBER, BLUE, BRIGHT, SUB, TEAL
from .widgets import browser


class ExportJob(QThread):
    def __init__(self, run, destination, indices, clock, link_capacity=DEFAULT_CAPACITY):
        super().__init__()
        self.capture, self.destination = run, destination
        self.indices, self.clock = indices, clock
        self.link_capacity = link_capacity
        self.error = None

    def run(self):
        try:
            capture = self.capture
            if isinstance(capture, Path):
                capture = Run(capture, link_capacity=self.link_capacity)
            export_run(capture, self.destination, self.indices, self.clock)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
            self.error = str(exc)


GROUPS = {
    "hotspots": ("Overview", lambda g: f"{short_op(g['operation'])} · {g['layer']} · {g['phase']}"),
    "steps": ("By step", lambda g: f"Step {g['step']}"),
    "phases": ("By pass", lambda g: f"Step {g['step']} · {g['phase']}"),
    "layers": ("By layer", lambda g: g["layer"]),
    "by_operation": ("By operation", lambda g: short_op(g["operation"])),
    "kernels": ("By kernel", lambda g: f"{g['kind']} · {g['kernel']}"),
}


def number(value):
    if value is None:
        return "—"
    if isinstance(value, float) and value >= 10000:
        return f"{value:,.0f}"
    return f"{value:,}" if isinstance(value, int) else f"{value:,.4g}"


def amount(value):
    return size_text(value) if value is not None else "—"


class TimelineSummary(QWidget):
    """Keep selection totals visible while the charts scroll or scrub."""

    metrics: ClassVar = {
        "cycles": (
            "Total cycles",
            "timed_calls",
            "Sum of complete simulated dispatch spans. Gaps are excluded and overlaps count twice.",
        ),
        "host_ns": ("Host time", "host_calls", "Sum of recorded CPU call durations."),
        "ops": (
            "Compute",
            "compute_calls",
            "Estimated logical work. Each multiply-add counts as two operations.",
        ),
        "payload_bytes": (
            "Data moved",
            "traffic_calls",
            "Recorded NoC reads and writes. Multicast counts once per command.",
        ),
        "logical_bytes": (
            "Logical I/O",
            "tensor_calls",
            "Sum of logical input and output tensor sizes, including views.",
        ),
        "ops_per_byte": (
            "Ops / byte",
            "intensity_calls",
            (
                "Logical operations divided by NoC payload bytes across calls with both values.\n"
                "Reusing data can increase this ratio."
            ),
        ),
        "ops_per_cycle": (
            "Ops / cycle",
            "throughput_calls",
            (
                "Logical operations divided by simulated cycles across calls with both values.\n"
                "Higher throughput means more work per cycle."
            ),
        ),
        "core_pct": (
            "Core utilization",
            "core_calls",
            (
                "Active Tensix cores divided by available cores, summed across recorded calls.\n"
                "A core counts once per call, regardless of how long it ran."
            ),
        ),
        "padding_pct": (
            "Padding overhead",
            "tensor_calls",
            "Extra padded bytes divided by logical bytes. Tile alignment can reduce padding.",
        ),
    }

    def __init__(self):
        super().__init__()
        self.setObjectName("timelineSummary")
        self.setAccessibleName("Timeline performance totals")
        self.setToolTip("Totals for matching calls. * indicates partial coverage.")
        grid = QGridLayout(self)
        grid.setContentsMargins(12, 9, 12, 9)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        grid.setColumnMinimumWidth(1, 92)
        grid.setRowMinimumHeight(0, 29)
        grid.setRowStretch(len(self.metrics) + 1, 1)
        title = QLabel("Performance")
        title.setObjectName("heading")
        self.scope = QLabel()
        self.scope.setObjectName("sub")
        grid.addWidget(title, 0, 0)
        grid.addWidget(self.scope, 0, 1, Qt.AlignmentFlag.AlignRight)
        self.fields = {}
        for row, (key, (name, _, _)) in enumerate(self.metrics.items(), 1):
            label, value = QLabel(name), QLabel()
            label.setObjectName("sub")
            value.setAccessibleName(name)
            value.setObjectName("rate" if key.startswith("ops_per_") else "metric")
            grid.addWidget(label, row, 0)
            grid.addWidget(value, row, 1, Qt.AlignmentFlag.AlignRight)
            self.fields[key] = label, value

    @staticmethod
    def format_value(key, value):
        if value is None:
            return "—"
        if key.endswith("_bytes"):
            return size_text(value)
        if key.endswith("_pct"):
            return f"{number(value)}%"
        if key == "ops":
            return f"{number(value / 1e6)} MOp" if value >= 1e6 else f"{number(value)} Op"
        if key == "host_ns":
            return f"{number(value / 1e6)} ms" if value >= 1e6 else f"{number(value)} ns"
        return number(value)

    def display(self, run, indices):
        self.setVisible(run is not None)
        if run is None:
            return
        totals = run.stats.totals(indices)
        calls, count = totals["calls"], len(run.events)
        scope = f"{calls:,} / {count:,}" if calls < count else f"{count:,}"
        self.scope.setText(f"{scope} calls" if count != 1 else f"{scope} call")
        for key, (label, value) in self.fields.items():
            if run.cpu:
                visible = key in ("host_ns", "ops", "logical_bytes")
            else:
                visible = key not in ("host_ns", "logical_bytes")
            label.setVisible(visible)
            value.setVisible(visible)
            if not visible:
                continue
            _, coverage, hint = self.metrics[key]
            known = totals[coverage]
            partial = totals[key] is not None and known < calls
            value.setText(self.format_value(key, totals[key]) + (" *" if partial else ""))
            tip = f"{hint}\nCoverage: {known:,} of {calls:,} calls."
            label.setToolTip(tip)
            value.setToolTip(tip)


class StatItem(QTreeWidgetItem):
    def __init__(self, title, row, columns, event_id):
        self.event_id = event_id
        self.values = [title] + [row.get(key) for key, _ in columns]
        super().__init__(
            [title]
            + [(amount if key.endswith("_bytes") else number)(row.get(key)) for key, _ in columns]
        )
        self.setToolTip(0, title + (f"\n{row['source']}" if row.get("source") else ""))
        for col in range(1, len(self.values)):
            self.setTextAlignment(col, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other):
        col = self.treeWidget().sortColumn()
        a, b = self.values[col], other.values[col]
        if a is None or b is None:
            descending = (
                self.treeWidget().header().sortIndicatorOrder() == Qt.SortOrder.DescendingOrder
            )
            return (a is not None if not descending else b is not None) and a != b
        return a < b


class Performance(QWidget):
    seek = Signal(int)
    export = Signal(bool)

    def __init__(self, selector):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        bar = QHBoxLayout()
        self.mode = selector
        for key, (label, _) in GROUPS.items():
            self.mode.addItem(label, key)
        bar.addWidget(self.mode, 1)
        bar.addWidget(help_button("performance", "Performance"))
        self.save = QPushButton("Export")
        menu = QMenu(self.save)
        menu.addAction("Entire run…", lambda: self.export.emit(False))
        self.filtered = menu.addAction("Filtered calls…", lambda: self.export.emit(True))
        self.save.setMenu(menu)
        bar.addWidget(self.save)
        layout.addLayout(bar)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.coverage = QLabel()
        self.coverage.setWordWrap(True)
        self.coverage.setObjectName("sub")
        layout.addWidget(self.coverage)
        self.table = QTreeWidget()
        self.table.setAccessibleName("Performance groups and calls")
        self.table.setUniformRowHeights(True)
        self.table.setHorizontalScrollMode(QTreeWidget.ScrollMode.ScrollPerPixel)
        self.table.setIndentation(16)
        self.table.setMinimumHeight(120)
        self.table.header().setStretchLastSection(False)
        self.table.itemClicked.connect(lambda item, _: self.jump(item.event_id))
        self.table.itemActivated.connect(lambda item, _: self.jump(item.event_id))
        layout.addWidget(self.table, 1)
        self.notes = browser()
        self.notes.setAccessibleName("Performance observations")
        self.notes.document().setDocumentMargin(6)
        self.notes.anchorClicked.connect(lambda url: self.seek.emit(int(url.path())))
        self.notes.setFixedHeight(124)
        layout.addWidget(self.notes)
        self.report = None
        self.mode.currentIndexChanged.connect(self.rebuild)

    def jump(self, event_id):
        self.seek.emit(self.positions[event_id])

    def display(self, run, indices, row, changed):
        if changed:
            self.save.setEnabled(run is not None)
            self.filtered.setEnabled(bool(indices))
            self.report = run.stats.selection(indices) if run and indices else None
            self.cpu = run and run.cpu
            self.positions = {run.events[i]["id"]: pos for pos, i in enumerate(indices)}
            self.current = None
            self.rebuild()
        if row >= 0:
            self.current = run.events[indices[row]]["id"]
            self.highlight(scroll=not changed)

    def highlight(self, scroll=False):
        self.table.clearSelection()
        matches = self.items.get(self.current, [])
        if matches:
            current = self.table.currentItem()
            item = next((i for i in matches if i is current or i.parent() is current), matches[0])
            target = item if item.parent().isExpanded() else item.parent()
            target.setSelected(True)
            if scroll:
                self.table.scrollToItem(target)

    def rebuild(self):
        self.items = {}
        self.table.clear()
        self.notes.hide()
        self.coverage.clear()
        if not self.report:
            self.summary.setText("No matching calls")
            return
        totals = self.report["totals"]
        key = self.mode.currentData()
        calls = totals["calls"]
        timing = (
            f"{number(totals['host_ns'])} host ns"
            if self.cpu
            else f"{number(totals['cycles'])} sim cycles"
        )
        figures = [
            (f"{calls:,} calls", BRIGHT),
            (timing, TEAL),
            (f"{number(totals['mops'])} MOp", AMBER),
        ]
        if not self.cpu:
            figures.append((f"{amount(totals['payload_bytes'])} NoC", BLUE))
        self.summary.setText(
            " &nbsp; · &nbsp; ".join(
                f'<b style="color:{color};font-size:15px">{value}</b>' for value, color in figures
            )
        )
        coverage = [f"Compute {totals['compute_calls']}/{calls}"]
        if not self.cpu:
            coverage.extend(
                [
                    f"Timing {totals['timed_calls']}/{calls}",
                    f"NoC {totals['traffic_calls']}/{calls}",
                ]
            )
        if key == "kernels":
            coverage.append("Enclosing dispatches may overlap across kernels.")
        self.coverage.setText("   ·   ".join(coverage))
        columns = [("calls", "Calls")]
        if self.cpu:
            columns.append(("host_ns", "Host ns"))
        else:
            columns.extend([("cycles", "Cycles"), ("cycle_pct", "Share %")])
        columns.append(("mops", "MOp"))
        if not self.cpu:
            columns.extend(
                [
                    ("payload_bytes", "NoC"),
                    ("ops_per_cycle", "Op/cycle"),
                    ("ops_per_byte", "Op/B"),
                    ("read_bytes", "Reads"),
                    ("write_bytes", "Writes"),
                    ("gap_cycles", "Gap cy"),
                    ("padding_bytes", "Padding"),
                    ("padding_pct", "Extra %"),
                    ("core_pct", "Cores %"),
                    ("peak_live_bytes", "Peak live"),
                    ("timed_calls", "Timed"),
                ]
            )
        columns.append(("logical_bytes", "Logical I/O"))
        table = self.table
        header = table.header()
        sort = (
            (table.sortColumn(), header.sortIndicatorOrder())
            if table.isSortingEnabled()
            else (2, Qt.SortOrder.DescendingOrder)
        )
        table.setSortingEnabled(False)
        table.setColumnCount(len(columns) + 1)
        table.setHeaderLabels(["Group / call", *(label for _, label in columns)])
        table.setColumnWidth(0, 270 if key in ("hotspots", "kernels") else 190)
        for col, (field, _) in enumerate(columns, 1):
            table.setColumnWidth(
                col, 104 if field.endswith("_bytes") else 70 if field == "calls" else 90
            )
        rows = self.report["operations"]
        for group in self.report[key]:
            ids = group["event_ids"]
            first = ids[0]
            parent = StatItem(GROUPS[key][1](group), group, columns, first)
            table.addTopLevelItem(parent)
            for event_id in ids:
                r = rows[self.positions[event_id]]
                title = (
                    f"#{r['number']} · {short_op(r['operation'])} · step {r['step']} · {r['phase']}"
                )
                child = StatItem(
                    title,
                    {
                        **r,
                        "calls": 1,
                        "timed_calls": int(r["cycles"] is not None),
                        "peak_live_bytes": r["live_bytes"],
                    },
                    columns,
                    event_id,
                )
                parent.addChild(child)
                self.items.setdefault(event_id, []).append(child)
        table.setSortingEnabled(True)
        table.sortItems(sort[0] if 0 <= sort[0] < table.columnCount() else 2, sort[1])
        table.scrollToTop()
        if not self.report[key]:
            self.coverage.setText("No kernel records for this selection.")
        self.highlight()
        if self.report["observations"]:
            links = [
                f'<p><a style="color:{TEAL}" href="{self.positions[n["event_id"]]}">↗</a> '
                f'<a style="color:{SUB}" href="{self.positions[n["event_id"]]}">{escape(n["message"])}</a></p>'
                for n in self.report["observations"]
            ]
            self.notes.setHtml("<b>Observations</b>" + "".join(links))
            self.notes.show()
