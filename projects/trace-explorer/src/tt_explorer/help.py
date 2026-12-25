"""Short, on-demand explanations for the active view."""

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QLabel, QMenu, QToolButton, QWidgetAction

from .style import ACTIVE_TENSIX, AMBER, MUTED, NETWORKS, SHARED, TEAL, TILES


def swatch(color, label):
    return f'<span style="color:{color}">■ {label}</span>'


TILE_KEY = (
    f"{swatch(ACTIVE_TENSIX, 'Active Tensix')} · {swatch(MUTED, 'No recorded activity')}<br>"
    f"{swatch(TILES['DRAM'], 'D · DRAM')} &nbsp; {swatch(TILES['Ethernet'], 'E · Ethernet')}<br>"
    f"{swatch(TILES['PCIe'], 'P · PCIe')} &nbsp; {swatch(TILES['ARC'], 'A · ARC')}"
)
ROUTE_KEY = (
    f"{swatch(NETWORKS[0], 'NoC 0')} east → south<br>"
    f"{swatch(NETWORKS[1], 'NoC 1')} north → west<br>"
    f"{swatch(SHARED, 'Orange')} shared by multiple flows"
)
PIN_LINK = (
    "Hover an arrow for payload and rate. Click it to pin the link, inspect its flows "
    "and chart its use across dispatches. <b>Esc</b> clears the pin."
)
CHART_CONTROLS = (
    "Click a blue step label to jump to its first visible operation.<br><br>"
    "<b>Steps</b> gives each operation equal width. <b>Cycles</b> shows kernel spans "
    "in simulated cycles since reset. Amber dashes mark incomplete timing.<br><br>"
    "Hover for values. Click or drag any chart to select an operation."
)
PATH_CONTROLS = "Choose the scope above. Drag to pan, Ctrl+wheel to zoom."

TOPICS = {
    "metrics": (
        "Timeline",
        (
            "Check multiple metrics to compare them on the same horizontal axis. "
            "Each chart has its own scale. Uncheck metrics to remove them."
        ),
    ),
    "layered": (
        "Layered graph",
        (
            "Solid lines link calls to dispatches and kernels. Dashed lines indicate "
            "shared source markers.<br><br>Click a block to highlight related calls. "
            "Double-click a stage for source."
        ),
    ),
    "flame": (
        "Flame graph",
        (
            "Width counts dispatches. Kernels split each dispatch equally."
            "<br>C = compute · D = data movement<br><br>Click a block to select a call."
        ),
    ),
    "timeline": (
        "Execution timeline",
        "Columns align calls and kernels in execution order. Click a column to select its operation.",
    ),
    "graph": (
        "Data flow",
        "Arrows connect producers to consumers. Choose a graph above, click a node for its source or Ctrl+wheel to zoom.",
    ),
    "source": (
        "Source",
        "The highlighted line matches the operation. Use the arrows to step through source and IR sites. Kernel files come from your local TT-Metal checkout.",
    ),
    "checks": (
        "Checks",
        "Each row compares a tensor to its CPU reference. Hover a cell for the full result. The worker log is below.",
    ),
    "chip": (
        "Chip / NoC",
        (
            f"{TILE_KEY}<br>Dots mark routers. White outlines mark the hovered or selected tile."
            "<br><br>Click a tile for its transfers. <b>Source only</b> isolates outgoing data."
            "<br><br>In Link load or Shared links, click an arrow to see its flows and rate history."
            "<br><br>Wheel: zoom · Middle drag: pan · <b>F</b>: fit"
        ),
    ),
    "chip-inspector": (
        "Chip inspector",
        (
            f"{TILE_KEY}<br><br>The inspector follows the active map. Click a tile for its "
            "traffic or a data source to isolate its transfers. Click a shared link or map "
            "arrow to see its flows across dispatches."
        ),
    ),
    "links": (
        "Link load",
        (
            f"{TILE_KEY}<br><br>{ROUTE_KEY}<br><br>Arrows trace modeled hops on the on-chip networks. "
            f"Thicker arrows carry more bytes. Edge stubs wrap around.<br><br>{PIN_LINK}"
        ),
    ),
    "shared": (
        "Shared links",
        f"{ROUTE_KEY}<br><br>These flows use the same hop in one dispatch, possibly at different times.<br><br>{PIN_LINK}",
    ),
    "endpoints": (
        "Endpoints",
        f"{TILE_KEY}<br><br>Arrows connect sources to destinations. Brighter tiles have more traffic. Hover a tile to reveal paths, or click it to filter transfers.",
    ),
    "noc": (
        "NoC rate",
        (
            f"{swatch(NETWORKS[0], 'NoC 0')} below · {swatch(NETWORKS[1], 'NoC 1')} above<br><br>"
            "Each bar shows total payload bytes divided by ticks in that dispatch."
        ),
    ),
    "noc-link": (
        "Pinned link",
        "Bytes crossing the selected hop per dispatch tick. Click a flow to show its first transfer, or a dispatch to jump to it. Esc clears the link.",
    ),
    "performance": (
        "Performance",
        (
            "Sort by any column. Expand a group to see its calls, or click an observation to jump. "
            "Totals include known values only. Shares use summed complete simulator spans, which may overlap. "
            "Ratios use calls with both measurements. Export the entire run or the current operation filters."
        ),
    ),
    "cycles": (
        "Duration",
        "Simulated cycles from the first kernel start to the last end of this dispatch.",
    ),
    "gap_cycles": (
        "Dispatch gap",
        "Cycles since the previous dispatch ended on this device, before filtering. Overlapping or missing boundaries leave gaps in the chart.",
    ),
    "ops_per_cycle": (
        "Throughput",
        "Estimated logical operations divided by simulated dispatch cycles.",
    ),
    "ops_per_byte": (
        "Arithmetic intensity",
        "Estimated logical operations per recorded NoC payload byte, including reads and writes.",
    ),
    "padding_pct": (
        "Padding overhead",
        "Extra padded tensor bytes divided by logical tensor bytes, including views.",
    ),
    "live_bytes": (
        "Tracked live bytes",
        "Sum of live allocations across all recorded memory pools at the dispatch timestamp.",
    ),
    "busiest_link_bpt": (
        "Busiest link",
        "Highest modeled directed hop payload per BRISC/NCRISC tick in this dispatch. Shared routes alone do not establish congestion.",
    ),
    "compute": (
        "Compute · MOp",
        "Estimated millions of logical operations per call. One multiply-add counts as two. Unknown operations leave gaps.",
    ),
    "transfer": (
        "Data transfer",
        f"{swatch(TEAL, 'Read')} · {swatch(AMBER, 'Write')}<br><br>Recorded NoC bytes per call. Multicast counts once.",
    ),
    "utilization": (
        "Core utilization",
        "Share of Tensix cores with recorded activity in this dispatch. A core counts once, regardless of how long it ran.",
    ),
    "memory": (
        "Memory",
        (
            "Logical size uses tensor shape. Padded size includes alignment. "
            "Live bytes count tracked buffers at dispatch."
        ),
    ),
    "details": (
        "Operation",
        (
            "Dispatch ID identifies the call. "
            "Cache hits indicate reuse. Select an operation to see its source and tensors."
        ),
    ),
    "kernels": (
        "Kernels",
        "Compute kernels perform arithmetic. Data-movement kernels exchange tiles. Click a file path to open its source.",
    ),
    "raw": (
        "Raw record",
        "The recorded event, graph associations and run context. The program hash identifies the compiled program.",
    ),
}


def help_button(topic, name):
    """Resolve the topic when opened so the explanation follows the current controls."""
    button = QToolButton()
    button.setObjectName("help")
    button.setText("?")
    button.setAccessibleName(f"{name} help")
    button.setToolTip(button.accessibleName())
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setFixedSize(21, 21)
    popup = QMenu(button)
    action = QWidgetAction(popup)
    text = QLabel()
    text.setTextFormat(Qt.TextFormat.RichText)
    text.setWordWrap(True)
    text.setFixedWidth(318)
    text.setMargin(12)
    action.setDefaultWidget(text)
    popup.addAction(action)

    def show():
        key = topic() if callable(topic) else topic
        title, body = TOPICS[key]
        if name == "Timeline":
            body += f"<br><br>{CHART_CONTROLS}"
        elif name == "Op path":
            body += f"<br><br>{PATH_CONTROLS}"
        elif name == "Inspector" and key == "memory":
            body += "<br><br>Select a dispatch to inspect tensor sizes. Choose Show live addresses to see individual buffers."
        text.setText(f"<b>{title}</b><br><br>{body}")
        text.updateGeometry()
        popup.adjustSize()
        popup.popup(button.mapToGlobal(QPoint(0, button.height() + 4)))

    button.clicked.connect(show)
    return button
