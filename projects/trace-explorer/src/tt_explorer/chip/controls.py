"""Independent chart controls and legends for one chip pane."""

from PySide6.QtCore import QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QToolButton,
    QWidget,
    QWidgetAction,
)

from tt_explorer.analysis.operations import size_text
from tt_explorer.ui.formatting import link_name
from tt_explorer.ui.help import HEAT_MODES, MAP_METRICS, explain_options
from tt_explorer.ui.style import (
    BG,
    BORDER,
    BRIGHT,
    HEAT_PALETTES,
    NETWORKS,
    NOC_HEAT,
    SUB,
    font,
    icon,
)
from tt_trace.traffic import DEFAULT_CAPACITY, METRICS, TILE_METRICS

OPTIONS = {**METRICS, **TILE_METRICS}
ARROWS = ("bytes", "byte_hops", "pressure_pct")
HEAT = ("pressure_pct", "shared_flows", "dram_bytes", "byte_hops", "off")
SHORT_NAMES = {
    "bytes": "Volume",
    "shared_flows": "Shared",
    "byte_hops": "Cost",
    "pressure_pct": "Est. demand",
    "dram_bytes": "DRAM",
}


def demand_text(pct):
    if pct is None:
        return "Unavailable"
    return f"{pct:.3g}% ({pct / 100:.3g}× capacity)"


DEMAND_NOTE = "Demand can exceed 100%. Physical utilisation and stalls are unknown."


def demand_details(row, ticks):
    if not ticks:
        return "Estimated link demand unavailable: incomplete BRISC/NCRISC kernel markers."
    return (
        f"Estimated link demand: {demand_text(row['pressure_pct'])}\n"
        f"{row['bytes']:,} B ÷ {ticks:,} ticks = {row['bytes_per_tick']:.4g} B/tick\n"
        f"Assumed capacity: {row['link_capacity_bpt']:g} B/tick per directed link"
    )


def metric_text(key, value):
    if value is None:
        return "Unavailable"
    if key == "pressure_pct" and value > 100:
        return demand_text(value)
    unit = OPTIONS[key][1]
    if unit == "B":
        return size_text(value)
    if unit == "B·hops":
        return size_text(value) + "·hops"
    if unit == "active":
        return "Active" if value else "Inactive"
    return f"{value:.3g} {unit}" if not isinstance(value, int) else f"{value:,} {unit}"


def difference_text(key, delta):
    if delta is None:
        return "Unavailable"
    sign = "+" if delta > 0 else "−" if delta < 0 else ""
    if key == "pressure_pct":
        return f"{sign}{abs(delta):.3g} pp"
    return sign + metric_text(key, abs(delta))


class NetworkPeaks(QWidget):
    """Use the existing rate line for two compact capacity gauges."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(20)
        self.setAccessibleName("Peak estimated link demand by NoC")
        self.hide()

    def display(self, data, ticks, rates):
        self.peaks = data.peak_pressure()
        self.rates = rates
        self.labels = ["—" if v is None else f"{v:.3g}%" for v in self.peaks]
        tip = ["Peak estimated link demand · bars end at 100%"]
        for noc, hop in enumerate(data.busiest_links()):
            if hop:
                tip.append(f"{link_name(hop)} · total NoC payload rate: {rates[noc]}")
                tip.append(demand_details(data.links[hop], ticks))
            else:
                tip.append(f"NoC {noc}: no routed payload")
        tip.append(DEMAND_NOTE)
        self.setToolTip("\n".join(tip))
        self.setAccessibleDescription(self.toolTip())
        self.show()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setFont(font(11))
        half = min(310, self.width() / 2)
        fm = p.fontMetrics()
        labels = [f"{value} peak" for value in self.labels]
        if any(v and v > 100 for v in self.peaks):
            labels = [
                demand_text(v) if v and v > 100 else text for v, text in zip(self.peaks, labels)
            ]
            if half < 75 + max(map(fm.horizontalAdvance, labels)):
                labels = self.labels
        elif half > 150 + max(fm.horizontalAdvance(rate) for rate in self.rates):
            labels = [f"{label}  ·  {rate}" for label, rate in zip(labels, self.rates)]
        width = max(
            12, half - 28 - fm.horizontalAdvance("NoC 0") - max(map(fm.horizontalAdvance, labels))
        )
        for noc in (0, 1):
            x = self.width() / 2 + (noc - 1) * half + 8
            title = f"NoC {noc}"
            p.setPen(QColor(NETWORKS[noc]))
            p.drawText(QRectF(x, 0, 38, 20), Qt.AlignmentFlag.AlignVCenter, title)
            bar = QRectF(x + fm.horizontalAdvance(title) + 6, 7, width, 6)
            p.fillRect(bar, QColor(BORDER))
            value = self.peaks[noc]
            if value:
                p.fillRect(
                    QRectF(bar.x(), bar.y(), max(1, width * min(1, value / 100)), 6),
                    QColor(NOC_HEAT[noc]),
                )
            p.drawText(
                QRectF(bar.right() + 6, 0, half, 20), Qt.AlignmentFlag.AlignVCenter, labels[noc]
            )
        p.end()


class MapLegend(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(21)
        self.entries = []

    def refresh(self, chip):
        self.entries = []
        self.dual = chip.heat_mode == "dual"
        self.ramp = HEAT_PALETTES[chip.palette_name]
        hint = ""
        if chip.heat_mode != "combined":
            self.ramp = (NOC_HEAT[0], BG, NOC_HEAT[1])
            hint = "\nCyan: NoC 0 · Purple: NoC 1\n" + (
                "White: high values on both NoCs"
                if self.dual
                else "Dark: balanced · Δ = NoC 0 − NoC 1"
            )
        for heat, key, limit in (
            (False, chip.arrow_key, chip.arrow_max),
            (True, chip.heat_key, chip.heat_max),
        ):
            if key == "off" or (not heat and not chip.show_arrows):
                continue
            text = metric_text(key, limit)
            if limit:
                if heat and chip.heat_mode == "imbalance":
                    text = "Δ ±" + text.replace(" %", " pp")
                else:
                    text = "0 – " + text
            self.entries.append((heat, key, text))
        if any(key == "pressure_pct" for _, key, _ in self.entries):
            hint += "\n" + MAP_METRICS["pressure_pct"]
        self.setToolTip(
            "\n".join(("Heat: " if heat else "Arrows: ") + text for heat, _, text in self.entries)
            + hint
        )
        self.update()

    def paintEvent(self, event):
        if not self.entries:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(font(11))
        p.setPen(QPen(QColor(SUB), 1))
        half = self.width() / len(self.entries)
        for i, (heat, key, text) in enumerate(self.entries):
            x = i * half + 4
            width = min(74, half * 0.28)
            rect = QRectF(x, 7, width, 7)
            if heat and self.dual:
                for j, color in enumerate((*NOC_HEAT, BRIGHT)):
                    ramp = QLinearGradient(rect.topLeft(), rect.topRight())
                    ramp.setColorAt(0, QColor(BG))
                    ramp.setColorAt(1, QColor(color))
                    p.fillRect(QRectF(x, 5 + 4 * j, width, 3), ramp)
            elif heat:
                ramp = QLinearGradient(rect.topLeft(), rect.topRight())
                for j, color in enumerate(self.ramp):
                    ramp.setColorAt(j / (len(self.ramp) - 1), QColor(color))
                p.fillRect(rect, ramp)
            else:
                for j in range(4):
                    height = 1 + j * 2
                    p.fillRect(
                        QRectF(x + j * width / 4, 10 - height / 2, width / 4 - 2, height),
                        QColor(SUB),
                    )
            space = max(0, int(half - width - 12))
            if p.fontMetrics().horizontalAdvance(text) > space:
                text = text.removeprefix("0 – ")
                if key == "shared_flows":
                    text = text.replace(" " + OPTIONS[key][1], "")
                if key == "byte_hops":
                    text = text.replace("·hops", "·h")
            p.drawText(
                QRectF(rect.right() + 6, 0, space, 20),
                Qt.AlignmentFlag.AlignVCenter,
                p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, space),
            )
        p.end()


class MapControls(QWidget):
    changed = Signal()

    def __init__(self, combo, config, capacity=DEFAULT_CAPACITY):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        self.arrow = combo("Arrow width")
        self.heat = combo("Heat map overlay")
        for field, label, choices in (
            (self.arrow, "Arrows", ARROWS),
            (self.heat, "Heat", HEAT),
        ):
            field.short_names = SHORT_NAMES
            for metric in choices:
                field.addItem("Off" if metric == "off" else OPTIONS[metric][0], metric)
            explain_options(field, MAP_METRICS)
            key = "arrow" if field is self.arrow else "heat"
            field.setCurrentIndex(max(0, field.findData(config.get(key, choices[0]))))
            field.view().setMinimumWidth(206)
            row.addWidget(QLabel(label))
            row.addWidget(field, 1)

        self.options = QToolButton()
        self.options.setObjectName("settings")
        self.options.setIcon(icon("settings"))
        self.options.setIconSize(QSize(18, 18))
        self.options.setFixedSize(30, 30)
        self.options.setAccessibleName("Map settings")
        self.options.setToolTip("Map settings · Heat, arrows and hover behaviour")
        self.options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.options)
        panel = QWidget()
        form = QFormLayout(panel)
        form.setContentsMargins(14, 12, 14, 12)
        self.heat_mode = combo("Heat map mode")
        for title, key in (
            ("Combined", "combined"),
            ("Dual NoC", "dual"),
            ("NoC imbalance", "imbalance"),
        ):
            self.heat_mode.addItem(title, key)
        explain_options(self.heat_mode, HEAT_MODES)
        self.heat_mode.setCurrentIndex(
            max(0, self.heat_mode.findData(config.get("heat_mode", "combined")))
        )
        form.addRow("Heat mode", self.heat_mode)
        self.show_arrows = QCheckBox("Show arrows")
        self.show_arrows.setToolTip("Hide the routes to inspect the heat overlay alone.")
        self.show_arrows.setChecked(config.get("show_arrows", True))
        form.addRow("", self.show_arrows)
        form.addRow("Link capacity", QLabel(f"{capacity:g} B/tick (assumed)"))
        heading = QLabel("HOVER PREVIEW")
        heading.setObjectName("caption")
        form.addRow(heading)
        self.direction = combo("Hover direction")
        for title, key in (("Both", "both"), ("Incoming", "incoming"), ("Outgoing", "outgoing")):
            self.direction.addItem(title, key)
        self.direction.setCurrentIndex(max(0, self.direction.findData(config.get("direction"))))
        self.direction.setMinimumWidth(145)
        form.addRow("Direction", self.direction)
        self.depth = combo("Maximum hover depth")
        for depth in (1, 2, 3, 4, 0):
            self.depth.addItem(str(depth) if depth else "All", depth)
        self.depth.setCurrentIndex(max(0, self.depth.findData(config.get("depth", 1))))
        self.depth.setToolTip("Count transfers between endpoints. Router hops do not add depth.")
        form.addRow("Maximum depth", self.depth)
        self.progressive = QCheckBox("Expand progressively")
        self.progressive.setChecked(config.get("progressive", True))
        form.addRow("", self.progressive)
        self.delay = QDoubleSpinBox()
        self.delay.setAccessibleName("Delay per hover level")
        self.delay.setRange(0.5, 5.0)
        self.delay.setDecimals(1)
        self.delay.setSingleStep(0.5)
        self.delay.setSuffix(" s")
        self.delay.setValue(config.get("delay", 2.0))
        form.addRow("Delay per level", self.delay)
        self.tooltips = QCheckBox("Show map tooltips")
        self.tooltips.setToolTip("Show details over tiles, physical links and direct arrows.")
        self.tooltips.setChecked(config.get("tooltips", False))
        form.addRow("", self.tooltips)
        action = QWidgetAction(menu)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        self.options.setMenu(menu)
        row.addWidget(self.options)
        self.legend = MapLegend()
        self.peaks = NetworkPeaks()
        self.preferred_heat = self.heat.currentData()
        self.heat_mode.currentIndexChanged.connect(self.sync)
        self.arrow.currentIndexChanged.connect(self.sync)
        self.heat.currentIndexChanged.connect(self.choose_heat)
        self.heat.activated.connect(self.choose_heat)
        self.show_arrows.toggled.connect(self.sync)
        self.tooltips.toggled.connect(self.sync)
        self.direction.currentIndexChanged.connect(self.sync)
        self.depth.currentIndexChanged.connect(self.sync)
        self.progressive.toggled.connect(self.sync)
        self.delay.valueChanged.connect(self.sync)
        self.sync()

    def choose_heat(self):
        if self.preferred_heat != self.heat.currentData():
            self.preferred_heat = self.heat.currentData()
            self.sync()

    def sync(self):
        self.arrow.setEnabled(self.show_arrows.isChecked())
        self.progressive.setEnabled(self.depth.currentData() != 1)
        self.delay.setEnabled(self.progressive.isEnabled() and self.progressive.isChecked())
        self.changed.emit()

    def effective_mode(self, network, timed):
        # Keep the user's choice across dispatches with incomplete timing.
        fallback = not timed and self.preferred_heat == "pressure_pct"
        heat = "shared_flows" if fallback else self.preferred_heat
        with QSignalBlocker(self.heat):
            self.heat.model().item(self.heat.findData("pressure_pct")).setEnabled(timed)
            self.arrow.model().item(self.arrow.findData("pressure_pct")).setEnabled(timed)
            self.heat.setCurrentIndex(self.heat.findData(heat))
        tip = self.heat.currentData(Qt.ItemDataRole.ToolTipRole)
        if fallback:
            tip += "<br>Showing shared flows because estimated link demand needs complete kernel timing."
        self.heat.setToolTip(tip)
        available = network is None and heat != "off"
        self.heat_mode.setEnabled(available)
        self.heat_mode.setToolTip(
            self.heat_mode.currentData(Qt.ItemDataRole.ToolTipRole)
            if available
            else "Choose Both NoCs and a traffic heat metric to compare networks."
        )
        return self.heat_mode.currentData() if available else "combined"

    def settings(self):
        return {
            "heat_mode": self.heat_mode.currentData(),
            "arrow": self.arrow.currentData(),
            "heat": self.preferred_heat,
            "show_arrows": self.show_arrows.isChecked(),
            "tooltips": self.tooltips.isChecked(),
            "direction": self.direction.currentData(),
            "depth": self.depth.currentData(),
            "progressive": self.progressive.isChecked(),
            "delay": self.delay.value(),
        }
