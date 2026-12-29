"""Chip pane for the trace workspace."""

from PySide6.QtCore import QPointF, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QBoxLayout,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.analysis.operations import short_op, size_text
from tt_explorer.chip.controls import MapControls
from tt_explorer.chip.map import ChipMap
from tt_explorer.chip.memory import summary
from tt_explorer.chip.navigation import TrafficNavigation
from tt_explorer.chip.npe import Player
from tt_explorer.ui.controls import MetricLabel, box, button, combo, label
from tt_explorer.ui.formatting import link_name, rate_text
from tt_explorer.ui.help import (
    FABRICS,
    MAP_VIEWS,
    explain_options,
    help_button,
)
from tt_explorer.ui.style import NETWORKS, SHARED
from tt_topology import Link
from tt_trace.traffic import MapMetrics, transfer_bytes


class ChipPane(QWidget):
    activated = Signal(object)
    pin_changed = Signal(object)
    details_changed = Signal(object, bool)

    def __init__(self, selection, config):
        super().__init__()
        self.selection = selection
        self.config = config
        layout = QVBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        self.link_history = {}
        self.commands = self.all_commands = []
        self.selection_data = MapMetrics()
        self.selection_count = 0
        self.capture_path = ""
        filters, row = box(spacing=4)
        self.map_mode = combo("Map view")
        self.map_mode.addItem("Physical routes", "links")
        self.map_mode.addItem("Shared routes", "shared")
        self.map_mode.addItem("Direct connections", "endpoints")
        self.map_mode.short_names = {"links": "Physical", "shared": "Shared", "endpoints": "Direct"}
        self.map_mode.view().setMinimumWidth(184)
        explain_options(self.map_mode, MAP_VIEWS)
        row.addWidget(self.map_mode, 3)
        self.network = combo("NoC fabric")
        self.network.addItem("Both NoCs", None)
        self.network.addItem("NoC 0", 0)
        self.network.addItem("NoC 1", 1)
        explain_options(self.network, FABRICS)
        for key, item in (("map", self.map_mode), ("network", self.network)):
            item.setCurrentIndex(self.config.get(key, 0))
            item.currentIndexChanged.connect(self.change_map)
        row.addWidget(self.network, 2)
        self.map_controls = MapControls(
            combo, self.config.get("metrics", {}), self.selection.link_capacity
        )
        self.map_controls.changed.connect(self.change_metrics)
        self.recorded_controls = ChipControls(filters, self.map_controls)
        layout.addWidget(self.recorded_controls)
        actions, row = box(spacing=5)
        row.setContentsMargins(6, 0, 6, 2)
        self.chip_title = MetricLabel()
        self.chip_title.setObjectName("heading")
        row.addWidget(self.chip_title, 1)
        row.addWidget(self.map_controls.legend, 2)
        self.player = Player(selection, config.get("npe", {}))
        row.addWidget(self.player.status, 1)
        self.player.status.hide()
        self.clear_core = QPushButton("Reset")
        self.clear_core.setToolTip("Clear pinned link or tile")
        self.clear_core.clicked.connect(lambda: self.pick_core(None))
        self.source_only = QPushButton("Source only")
        self.source_only.setCheckable(True)
        self.source_only.setToolTip("Outgoing transfers")
        self.source_only.toggled.connect(self.change_map)
        self.chip_map = ChipMap()
        self.memory = QPushButton("Memory")
        self.memory.setCheckable(True)
        self.memory_preference = config.get("memory_overlay", True)
        self.memory.toggled.connect(self.toggle_memory)
        row.addWidget(self.memory)
        self.zoom_label = label("100%")
        self.zoom_label.setToolTip("Chip zoom")
        row.addWidget(self.zoom_label)
        row.addWidget(button("fit", "Fit chip  F", lambda: self.visible_map.fit()))
        self.npe = QPushButton("TT-NPE")
        self.npe.setCheckable(True)
        self.npe.setToolTip("Play simulated NoC demand for this dispatch or step")
        self.npe.toggled.connect(self.switch_source)
        row.addWidget(self.npe)
        row.addWidget(help_button("chip", "Chip"))
        layout.addWidget(actions)
        self.memory_label = MetricLabel()
        self.memory_label.hide()
        layout.addWidget(self.memory_label)
        self.chip_map.picked.connect(self.pick_core)
        self.chip_map.link_picked.connect(self.pick_link)
        self.chip_map.pair_picked.connect(self.pick_pair)
        self.chip_map.focused.connect(self.activate_chip)
        layout.addWidget(self.chip_map, 1)
        self.flow = label("")
        self.flow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.flow.setWordWrap(True)
        self.flow_detail = self.flow_rates = ""
        self.chip_map.preview_changed.connect(self.display_flow)
        layout.addWidget(self.flow)
        layout.addWidget(self.map_controls.peaks)
        self.navigation = nav = TrafficNavigation(
            self.config.get("navigation", {}), self.source_only, self.clear_core
        )
        self.transfer = nav.slider
        self.tx_prev, self.tx_next, self.tx_all = nav.prev, nav.next, nav.show_all
        nav.changed.connect(self.select_transfer)
        nav.mode.currentIndexChanged.connect(self.change_navigation)
        nav.play.clicked.connect(self.activate_chip)
        layout.addWidget(nav)
        self.player.hide()
        self.player.changed.connect(lambda: self.details_changed.emit(self, True))
        self.player.map.focused.connect(self.activate_chip)
        for view in (self.chip_map, self.player.map):
            view.zoom_changed.connect(lambda value: self.zoom_label.setText(f"{value}%"))
        layout.addWidget(self.player, 1)

    @property
    def visible_map(self):
        return self.player.map if self.npe.isChecked() else self.chip_map

    def toggle_memory(self, checked):
        self.memory_preference = checked
        self.update_memory()
        self.activate_chip()
        self.details_changed.emit(self, True)

    def update_memory(self):
        run = self.selection.run
        available = bool(run and run.chip and run.occupancy)
        visible = available and self.memory_preference
        with QSignalBlocker(self.memory):
            self.memory.setChecked(visible)
        self.memory.setVisible(available)
        self.memory.setEnabled(available)
        self.memory.setToolTip(
            "Show dispatch reservations · L1 in teal, DRAM in amber, ≥90% in red. Dashed means unknown."
        )
        self.memory_label.setVisible(visible)
        snapshot = run.occupancy.sample(self.selection.event) if available else None
        for view in (self.chip_map, self.player.map):
            view.show_memory = visible
            if snapshot is not None:
                view.memory = snapshot
            view.update()
        if visible:
            self.memory_label.display(
                f"{summary(snapshot)} · teal L1 · amber DRAM · red ≥90% · dashed unknown",
                summary(snapshot),
            )

    def switch_source(self, simulated):
        self.navigation.play.setChecked(False)
        self.npe.setText("← Recorded" if simulated else "TT-NPE")
        self.npe.setToolTip(
            "Return to recorded commands" if simulated else "Play simulated NoC demand"
        )
        for widget in (
            self.recorded_controls,
            self.chip_map,
            self.flow,
            self.navigation,
            self.map_controls.legend,
        ):
            widget.setVisible(not simulated)
        previous = self.chip_map if simulated else self.player.map
        if simulated:
            self.map_controls.peaks.hide()
            event = self.selection.event
            self.recorded_position = self.selection.indices, self.selection.row
            self.chip_title.display(
                f"TT-NPE · {short_op(event['operation'])} · #{event['dispatch_id']}"
            )
            self.player.configure()
        elif self.selection.event:
            indices, row = self.recorded_position
            if indices is self.selection.indices and row == self.selection.row:
                self.refresh_flow()
            else:
                self.filter_traffic()
        self.player.setVisible(simulated)
        self.player.status.setVisible(simulated)
        self.visible_map.zoom = previous.zoom
        self.visible_map.pan(previous.offset)
        if self.selection.event:
            self.activate_chip()
            self.pin_changed.emit(self)

    def save_controls(self):
        chip = self.chip_map
        link = chip.selected_link
        pair = chip.selected_pair
        self.config.update(
            map=self.map_mode.currentIndex(),
            metrics=self.map_controls.settings(),
            navigation=self.navigation.settings(),
            npe=self.player.settings(),
            memory_overlay=self.memory_preference,
            network=self.network.currentIndex(),
            zoom=self.visible_map.zoom,
            offset=self.visible_map.offset,
            tile=list(chip.selected) if chip.selected else [],
            source_only=self.source_only.isChecked(),
            link=[link.noc, *link.start, *link.end] if link else [],
            pair=[*pair[0], *pair[1], pair[2]] if pair else [],
            chip_run=self.capture_path,
        )

    def display(self, new_run, changed):
        event = self.selection.event or {}
        self.update_memory()
        available = bool(
            event.get("dispatch_id") is not None and self.selection.run.matched_traffic
        )
        self.npe.setEnabled(available)
        if new_run or not available:
            self.npe.setChecked(False)
            self.player.configure()
        if not self.selection.run or not self.selection.run.chip:
            self.chip_map.group = None
            self.link_history = {}
            self.filter_traffic()
            return
        if new_run:
            self.capture_path = str(self.selection.run.path)
            self.load_chip()
        self.chip_map.group = self.selection.run.traffic.get(
            (event.get("device"), event.get("dispatch_id"))
        )
        if self.npe.isChecked():
            self.chip_title.display(
                f"TT-NPE · {short_op(event['operation'])} · #{event['dispatch_id']}"
            )
            self.player.configure()
            return
        self.filter_traffic()

    def load_chip(self):
        chip = self.chip_map
        chip.chip = self.selection.run.chip
        chip.clock = self.selection.clock or self.selection.run.clock
        chip.mode = self.map_mode.currentData()
        chip.fit()
        chip.zoom = max(1, min(8, self.config.get("zoom", 1)))
        chip.pan(self.config.get("offset", QPointF()))
        self.zoom_label.setText(f"{chip.zoom:.0%}")
        chip.selected = chip.selected_link = chip.selected_pair = None
        self.link_history = {}
        if self.config.get("chip_run") == str(self.selection.run.path):
            tile = tuple(self.config.get("tile", []))
            if tile in chip.chip.tiles:
                chip.selected = tile
            if self.config.get("link") and self.selection.event is not None:
                noc, x, y, dx, dy = self.config["link"]
                chip.selected_link = Link(noc, (x, y), (dx, dy))
                self.link_history = self.selection.run.stats.link_history(
                    self.selection.event["device"], chip.selected_link
                )
            elif self.config.get("pair") and chip.mode == "endpoints":
                x, y, dx, dy, noc = self.config["pair"]
                chip.selected_pair = (x, y), (dx, dy), noc
        with QSignalBlocker(self.source_only):
            self.source_only.setChecked(bool(chip.selected and self.config.get("source_only")))

    def activate_chip(self):
        self.activated.emit(self)

    def change_navigation(self):
        self.select_flow(self.chip_map.flow_index)
        self.activate_chip()

    def select_transfer(self, pos):
        if not self.navigation.timer.isActive():
            self.activate_chip()
        self.show_transfer(pos)

    def pick_core(self, point, source=False):
        if self.npe.isChecked():
            self.player.map.follow_tile(point)
            return
        self.unpin()
        self.chip_map.selected = point
        with QSignalBlocker(self.source_only):
            self.source_only.setChecked(source)
        self.filter_traffic()
        self.activate_chip()

    def inspect_traffic(self, url):
        if self.npe.isChecked():
            if url.scheme() == "clear":
                self.player.map.follow_tile(None)
            return
        action = url.scheme()
        if action == "clear":
            self.pick_core(None)
        elif action == "shared":
            self.chip_map.expand_shared = not self.chip_map.expand_shared
            self.details_changed.emit(self, True)
        elif action == "link":
            noc, x, y, dx, dy = map(int, url.path().split(","))
            self.pick_link(Link(noc, (x, y), (dx, dy)))
        elif action == "flow":
            self.select_flow(None if url.path() == "all" else int(url.path()))
        elif action == "op":
            self.selection.seek.emit(int(url.path()))
        else:
            self.pick_core(tuple(map(int, url.path().split(","))), source=True)

    def change_map(self):
        self.unpin()
        self.chip_map.mode = self.map_mode.currentData()
        self.filter_traffic()
        self.activate_chip()

    def unpin(self):
        self.chip_map.selected_link = None
        self.chip_map.selected_pair = None
        self.link_history = {}
        self.pin_changed.emit(self)

    def pick_pair(self, pair):
        preview = self.chip_map.preview if pair and pair == self.chip_map.hover_pair else None
        self.unpin()
        self.chip_map.selected = None
        self.chip_map.selected_pair = pair
        with QSignalBlocker(self.source_only):
            self.source_only.setChecked(False)
        self.filter_traffic(preview=preview)
        self.activate_chip()

    def pick_link(self, link):
        preview = self.chip_map.preview if link and link == self.chip_map.hover_link else None
        self.unpin()
        if link is not None and self.selection.event is not None:
            self.chip_map.selected = None
            self.chip_map.selected_link = link
            with QSignalBlocker(self.source_only):
                self.source_only.setChecked(False)
            device = self.selection.event["device"]
            self.link_history = self.selection.run.stats.link_history(device, link)
        self.filter_traffic(preview=preview)
        self.pin_changed.emit(self)
        self.activate_chip()

    def filter_traffic(self, *_, preview=None):
        chip = self.chip_map
        chip.network = self.network.currentData()
        self.source_only.setVisible(chip.selected is not None)
        commands = []
        if chip.group:
            for t in chip.group.transfers:
                if chip.network is not None and t.noc != chip.network:
                    continue
                if chip.selected and chip.selected != t.issuer and chip.selected not in t.peers:
                    continue
                if self.source_only.isChecked() and t.source != chip.selected:
                    continue
                commands.append(t)
        self.selection_data = MapMetrics()
        index = self.selection.index
        if index is not None and (chip.group or self.selection.run.occupancy):
            subset = commands if chip.group and len(commands) != len(chip.group.transfers) else None
            self.selection_data = self.selection.run.stats.chip_metrics(index, subset)
        self.all_commands = chip.load_commands(commands, self.selection_data)
        self.selection_count = len(commands)
        chip.history = []
        if chip.selected_link:
            for pos, i in enumerate(self.selection.indices):
                volume = self.link_history.get(i)
                if volume:
                    event = self.selection.run.events[i]
                    layer = "+".join(self.selection.run.modules[i]) or short_op(event["operation"])
                    title = f"#{event['dispatch_id']} · {layer} · {event['step']} {event['phase']}"
                    chip.history.append((pos, title, volume))
            chip.history.sort(key=lambda item: -item[2])
        # Removing a tile pin can reveal larger flows on the same link. Keep
        # the route the user actually hovered when they clicked it.
        index = 0 if chip.choices else None
        if preview:
            flow = preview.flows[0]
            for i, choice in enumerate(chip.choices):
                if flow.commands[0].flow_key == choice.commands[0].flow_key:
                    index = i
                    break
        self.select_flow(index)

    def select_flow(self, index):
        """Keep the pinned link's history while isolating all commands of a flow."""
        chip = self.chip_map
        chip.flow_index = index
        by_flow = self.navigation.mode.currentData() == "flow"
        self.commands = (
            self.all_commands if index is None or by_flow else chip.choices[index].commands
        )
        # Pinned choices use the inspector's size order. Otherwise keep the
        # dispatch's first-issue order, including any fabric and tile filters.
        flows = (
            chip.choices if chip.selected_link or chip.selected_pair else self.selection_data.flows
        )
        pos = index + 1 if by_flow and index is not None else 0
        self.navigation.reset(self.commands, flows, pos)
        self.show_transfer(pos)

    def change_metrics(self):
        """Style changes preserve the selected transfer, pin, camera and call filters."""
        previous = self.chip_map.heat_mode
        self.apply_metrics(self.chip_map.map_data)
        if self.chip_map.heat_mode != previous:
            self.refresh_flow()
        self.activate_chip()

    def apply_metrics(self, data):
        controls = self.map_controls
        chip = self.chip_map
        peaks = self.selection.run.stats.map_maxima(self.selection.indices) if data.tiles else {}
        chip.configure_metrics(data, controls, peaks)

    def show_transfer(self, pos):
        chip = self.chip_map
        mode = self.navigation.mode.currentData()
        if mode == "flow" and chip.choices:
            chip.flow_index = pos - 1 if pos else None
        transfers = self.navigation.selection()
        data = self.selection_data
        if len(transfers) != self.selection_count:
            data = self.selection.run.stats.chip_metrics(self.selection.index, transfers)
        kind = {"transfer": "TRANSFER", "flow": "FLOW", "time": "TIME WINDOW"}[mode]
        chip.set_transfers(transfers, data, selection=kind if pos else None)
        if mode == "time" and pos:
            chip.issue_window = self.navigation.windows.bounds(pos)
        self.clear_core.setVisible(chip.pinned or bool(pos))
        self.apply_metrics(data)
        self.details_changed.emit(self, False)
        self.refresh_flow()

    def refresh_flow(self):
        chip = self.chip_map
        peaks = self.map_controls.peaks
        self.flow_detail = self.flow_rates = ""
        if chip.heat_mode == "combined" or not chip.group:
            peaks.hide()
        event = self.selection.event
        if not chip.chip or event is None:
            self.chip_title.display("")
            self.flow.clear()
            return
        dispatch = f"#{event.get('dispatch_id', '—')}"
        operation = short_op(event["operation"])
        title = f"{operation}  ·  {dispatch}"
        self.chip_title.display(title, f"{dispatch}  {operation}")
        self.chip_title.setToolTip(f"{chip.chip.arch} / {title}")
        self.flow.setTextFormat(Qt.TextFormat.RichText)
        if chip.group:
            reads, writes = transfer_bytes(chip.transfers)
            nets = chip.group.summary(chip.transfers)["networks"]
            rates = [rate_text(net["bytes_per_tick"], chip.clock) for net in nets]
            if chip.selected_link:
                mode = f"Pinned {link_name(chip.selected_link)}"
            elif chip.mode != "endpoints":
                shared = sum(use["shared"] for use in chip.loads.values())
                mode = (
                    f"<span style='color:{SHARED}'>{shared} shared</span> / {len(chip.loads)} links"
                )
            else:
                mode = "Core I/O (KiB)" if chip.dense else "Source → destination"
            detail = (
                f"{len(chip.group.cores)} recorded cores   ·   {size_text(reads)} read   ·   "
                f"{size_text(writes)} written   ·   {mode}"
            )
            if chip.heat_mode == "combined":
                self.flow_rates = (
                    f"<br><span style='color:{NETWORKS[0]}'>● NoC 0 &nbsp; {rates[0]}</span>  &nbsp; "
                    f"<span style='color:{NETWORKS[1]}'>● NoC 1 &nbsp; {rates[1]}</span>"
                )
            else:
                peaks.display(chip.map_data, chip.group.ticks, rates)
        else:
            source = "Saved" if chip.chip.captured else "Local reference"
            detail = f"{source} topology · No NoC records for this dispatch"
        self.flow_detail = detail
        self.display_flow()

    def display_flow(self):
        summary = self.chip_map.flow_summary()
        count = ""
        if self.chip_map.selection in ("FLOW", "TIME WINDOW"):
            n = len(self.chip_map.transfers)
            count = f"{n:,} command{'s' if n != 1 else ''} · "
        self.flow.setText(count + (summary or self.flow_detail) + self.flow_rates)


class ChipControls(QWidget):
    """Wrap the chip controls as the user drags the workspace splitters."""

    def __init__(self, filters, metrics):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 4, 6, 2)
        row.setSpacing(4)
        row.addWidget(filters, 4)
        row.addWidget(metrics, 5)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        direction = QBoxLayout.Direction
        self.layout().setDirection(
            direction.TopToBottom if self.width() < 620 else direction.LeftToRight
        )
