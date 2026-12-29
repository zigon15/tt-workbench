"""Inline TT-NPE controls. The step cursor concatenates dispatch-local estimates."""

from dataclasses import dataclass
from heapq import nsmallest
from math import nextafter
from time import monotonic

from PySide6.QtCore import QSignalBlocker, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QMenu,
    QPushButton,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from tt_explorer.analysis.operations import short_op, size_text
from tt_explorer.ui.controls import MetricLabel, box, button, combo, label
from tt_explorer.ui.style import AMBER, MUTED, NETWORKS, icon
from tt_trace.npe import RESOLUTIONS

from .demand import DemandMap
from .liquid import Fluid
from .navigation import MAX_POSITION
from .playback import Dispatch, Step


@dataclass(frozen=True)
class Scope:
    run: object
    step: int
    dispatch: int | None
    cycles: int
    visible: dict


class Task(QThread):
    progress = Signal(str)

    def __init__(self, work):
        super().__init__()
        self.work = work
        self.result = self.error = None

    def run(self):
        try:
            self.result = self.work(self.progress.emit, self.isInterruptionRequested)
        except KeyboardInterrupt:
            self.error = "Cancelled. Completed dispatches remain cached."
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)


class StepSlider(QSlider):
    timeline = None

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.timeline:
            return
        p = QPainter(self)
        for start, row in zip(self.timeline.offsets, self.timeline.rows, strict=True):
            x = 7 + round((self.width() - 14) * start / max(1, self.timeline.count - 1))
            missing = "error" in row
            p.setPen(QColor(AMBER if missing else MUTED))
            p.drawLine(x, 0, x, 8 if missing else 4)
        p.end()


class Player(QWidget):
    changed = Signal()

    def __init__(self, selection, config):
        super().__init__()
        self.selection = selection
        self.slot = 1
        self.worker = self.context = self.timeline = self.current = None
        self.seeking = False
        self.position = 0.0
        self.map = DemandMap()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        top, row = box(margin=3, spacing=4)
        self.scope = combo("Simulation scope", 106)
        self.scope.addItem("Dispatch", False)
        self.scope.addItem("Step", True)
        self.scope.setToolTip(
            "Step includes visible dispatches in the selected step, in report order."
        )
        self.resolution = combo("Cycles per TT-NPE timestep", 104)
        for cycles in RESOLUTIONS:
            self.resolution.addItem(f"{cycles} cycles" if cycles > 1 else "1 cycle*", cycles)
        self.resolution.setToolTip(
            "Simulation resolution. One cycle is experimental. Motion is interpolated."
        )
        self.load = QPushButton("Load cache")
        self.simulate = QPushButton("Simulate")
        self.simulate.setMinimumWidth(self.simulate.sizeHint().width() + 12)
        self.load.clicked.connect(lambda: self.start(False))
        self.simulate.clicked.connect(lambda: self.start(True))
        self.status = MetricLabel()
        self.calls = combo("Simulated dispatch")
        self.calls.currentIndexChanged.connect(self.select_call)
        self.calls.setMinimumWidth(122)
        self.calls.view().setMinimumWidth(320)
        for w in (self.scope, self.resolution, self.load, self.simulate, self.calls):
            row.addWidget(w)
        layout.addWidget(top)
        view, row = box(margin=3, spacing=4)
        self.style_choice = combo("Simulated overlay", 135)
        self.style_choice.addItem("Liquid flow", True)
        self.style_choice.addItem("Link demand", False)
        self.style_choice.setCurrentIndex(0 if config.get("liquid", True) else 1)
        self.network = combo("Simulated network", 118)
        self.network.addItem("Both NoCs", None)
        self.network.addItem("NoC 0", 0)
        self.network.addItem("NoC 1", 1)
        self.clear = QPushButton("Clear pin")
        self.clear.clicked.connect(lambda: self.map.follow_tile(None))
        self.pin = MetricLabel()
        self.options = self.fluid_options(config.get("fluid", {}))
        for w in (self.style_choice, self.network, self.options, self.clear):
            row.addWidget(w)
        self.legend = MetricLabel()
        row.addWidget(self.legend, 1)
        row.addWidget(self.pin, 1)
        layout.addWidget(view)
        layout.addWidget(self.map, 1)
        self.detail = label("")
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        self.slider = StepSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Simulated cycle across dispatches")
        self.slider.setToolTip(
            "Cycle within the selection · ticks mark dispatch boundaries · amber marks missing data"
        )
        self.slider.valueChanged.connect(self.scrub)
        layout.addWidget(self.slider)
        self.controls, row = box(margin=3, spacing=3)
        self.play = QPushButton("Play")
        self.play.setCheckable(True)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.tick)
        self.play.toggled.connect(self.playback)
        self.slider.sliderPressed.connect(lambda: self.play.setChecked(False))
        self.speed = QSpinBox()
        self.speed.setAccessibleName("Simulated cycles per second")
        self.speed.setRange(1, 1_000_000)
        self.speed.setSuffix(" cyc/s")
        self.speed.setValue(config.get("cycles_per_second", 160))
        self.speed.setSingleStep(20)
        self.speed.setKeyboardTracking(False)
        self.loop = QCheckBox("Loop")
        self.loop.setChecked(True)
        self.peak = QPushButton("Peak")
        self.peak.setToolTip(
            "Visit up to 100 local demand peaks, highest first, for the visible routes"
        )
        self.peak.clicked.connect(self.find_peak)
        restart = QPushButton("↺")
        restart.setAccessibleName("Restart")
        restart.setToolTip("Return to the first cycle")
        restart.clicked.connect(lambda: self.seek(0))
        row.addWidget(restart)
        row.addWidget(self.play)
        for direction, symbol, text in ((-1, "prev", "Previous"), (1, "next", "Next")):
            row.addWidget(button(symbol, f"{text} cycle", lambda _, d=direction: self.advance(d)))
        for direction, caption in ((-1, "‹ Tx"), (1, "Tx ›")):
            tx = QPushButton(caption)
            tx.setToolTip("Previous transfer start" if direction < 0 else "Next transfer start")
            tx.clicked.connect(lambda _, d=direction: self.transaction(d))
            row.addWidget(tx)
        for w in (self.peak, self.speed, self.loop):
            row.addWidget(w)
        layout.addWidget(self.controls)
        self.scope.currentIndexChanged.connect(self.configure)
        self.resolution.currentIndexChanged.connect(self.configure)
        self.network.currentIndexChanged.connect(self.change_network)
        self.map.focus_changed.connect(self.refocus)
        self.style_choice.currentIndexChanged.connect(self.change_style)
        self.change_style()
        self.reset()

    def fluid_options(self, config):
        tool = QToolButton()
        tool.setObjectName("settings")
        tool.setFixedSize(30, 30)
        tool.setIcon(icon("settings"))
        tool.setToolTip("Liquid settings")
        tool.setAccessibleName("Liquid settings")
        tool.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(tool)
        panel = QWidget()
        form = QFormLayout(panel)
        self.knobs = {}
        for name, title, low, high in (
            ("l1_gain", "L1 / transfer area", 0, 256),
            ("dram_gain", "GDDR area", 0, 1048576),
            ("thickness", "Trail width", 40, 180),
            ("viscosity", "Viscosity", 0, 100),
            ("glow", "Glow", 0, 100),
            ("persistence", "Trail", 0, 500),
        ):
            knob = QSpinBox()
            knob.setAccessibleName(title)
            knob.setRange(low, high)
            knob.setSuffix(
                {"persistence": " cycles", "l1_gain": "×", "dram_gain": "×"}.get(name, "%")
            )
            if name == "l1_gain":
                # Migrate the old 1× default to Auto, preserving custom magnification.
                old = config.get("magnification", 1)
                knob.setValue(config.get(name, old if old > 1 else 0))
                knob.setSpecialValueText("Auto")
                knob.setToolTip(
                    "Auto fills one disk at the largest per-core byte count in the selected step "
                    "or dispatch. Transfers use the same scale. Set 1× for physical capacity."
                )
            else:
                knob.setValue(config.get(name, getattr(Fluid(), name)))
            if name == "dram_gain":
                knob.setSpecialValueText("Auto")
                knob.setToolTip(
                    "Auto fits all channel fills to one scale across the selection. Set 1× for physical scale."
                )
                knob.setStepType(QSpinBox.StepType.AdaptiveDecimalStepType)
            knob.valueChanged.connect(self.change_style)
            self.knobs[name] = knob
            form.addRow(title, knob)
        action = QWidgetAction(menu)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        tool.setMenu(menu)
        return tool

    def settings(self):
        return {
            "liquid": self.map.liquid,
            "fluid": {k: w.value() for k, w in self.knobs.items()},
            "cycles_per_second": self.speed.value(),
        }

    def change_style(self):
        self.map.liquid = self.style_choice.currentData()
        values = {k: w.value() for k, w in self.knobs.items()}
        l1_auto = values["l1_gain"] == 0
        dram_auto = values["dram_gain"] == 0
        l1 = "Auto" if l1_auto else f"{values['l1_gain']}×"
        if l1_auto:
            peak = self.l1_peak if self.timeline else 0
            capacity = self.map.chip.l1 if self.map.chip else None
            values["l1_gain"] = capacity / peak if capacity and peak else 1
            if peak and capacity:
                l1 = f"Auto · full at {size_text(peak)}"
        if dram_auto:
            values["dram_gain"] = self.auto_gain if self.timeline else 1
        self.map.fluid = Fluid(**values)
        if self.timeline:
            self.save_view()
        self.options.setEnabled(self.map.liquid)
        text = (
            f"L1 {l1} · GDDR {'Auto ' if dram_auto else ''}{self.map.fluid.dram_gain:,}×"
            if self.map.liquid
            else "Width: link demand up to 60.9 B/cycle"
        )
        self.legend.display(
            f"<span style='color:{NETWORKS[0]}'>● NoC 0</span> &nbsp; "
            f"<span style='color:{NETWORKS[1]}'>● NoC 1</span> &nbsp; {text}",
            text,
            rich=True,
        )
        self.map.update()

    def change_network(self):
        self.map.network = self.network.currentData()
        if self.map.tracked_link and self.map.network not in (None, self.map.tracked_link.noc):
            self.map.tracked_link = None
        self.refocus()

    def refocus(self):
        self.play.setChecked(False)
        self.peaks = None
        name = self.map.focus_name()
        self.clear.setVisible(bool(name))
        self.pin.setVisible(bool(name))
        self.legend.setVisible(not name)
        self.pin.display(name)
        if self.timeline:
            self.status.display(self.coverage)
            self.save_view()
            self.seek(self.position)

    def save_view(self):
        # Keep no Qt objects or decompressed timelines on the run.
        scale = self.map.fluid.l1_gain, self.map.fluid.dram_gain
        self.context.run.npe_views[self.slot] = (
            self.timeline,
            self.context.cycles,
            self.map.focus,
            scale,
        )

    def reset(self):
        self.play.setChecked(False)
        self.peaks = None
        self.timeline = self.slider.timeline = self.current = None
        self.change_style()
        self.map.present(None)
        self.calls.clear()
        self.calls.setEnabled(False)
        self.slider.setEnabled(False)
        self.controls.setEnabled(False)
        self.status.display("")
        self.detail.setText(
            "Load a cached timeline or simulate a full trace. Click a tile or link to follow it."
        )
        self.changed.emit()

    def configure(self):
        if self.seeking:
            return
        run, event = self.selection.run, self.selection.event
        if not event or not run.chip:
            if self.worker:
                self.worker.requestInterruption()
            self.context = None
            self.reset()
            return
        scope = self.scope.currentData()
        dispatch = None if scope else event.get("dispatch_id")
        visible = {
            run.events[i]["id"]: pos
            for pos, i in enumerate(self.selection.indices)
            if run.events[i]["step"] == event["step"]
        }
        context = Scope(run, event["step"], dispatch, self.resolution.currentData(), visible)
        if self.context != context:
            if self.worker:
                self.worker.requestInterruption()
            if self.context is None or self.context.run is not run:
                self.map.chip = run.chip
                self.map.selected = self.map.tracked_link = None
            self.context = context
            self.reset()
            self.refocus()
        elif self.timeline:
            self.play.setChecked(False)
            for i, row in enumerate(self.timeline.rows):
                if row["event_id"] == event["id"]:
                    if i != self.current:
                        self.seek(self.timeline.offsets[i])
                    break

    def start(self, simulate):
        if self.worker:
            self.worker.requestInterruption()
            return
        if not self.context:
            return
        scope = self.context
        self.reset()
        self.detail.setText("Checking saved NoC records…")

        def work(progress, cancelled):
            from tt_trace.npe.simulation import analyse

            report = analyse(
                scope.run.path,
                step=scope.step,
                dispatch=scope.dispatch,
                event_ids=set(scope.visible),
                cycles=scope.cycles,
                simulate=simulate,
                progress=progress,
                cancelled=cancelled,
            )
            progress("Reconstructing resident data…")
            report["timeline"] = Step.reconstruct(scope.run, report["dispatches"], cancelled)
            report["l1_peak"] = report["timeline"].peak_bytes(tuple)
            report["auto_gain"] = report["timeline"].channel_gain(scope.run.chip.dram)
            return report

        self.launch(work, lambda report: self.loaded(report, autoplay=simulate))

    def launch(self, work, receive):
        self.play.setChecked(False)
        self.simulate.setText("Cancel")
        for w in (self.load, self.scope, self.resolution, self.peak):
            w.setEnabled(False)
        self.worker = Task(work)
        self.job_context = self.context
        self.receive = receive
        self.worker.progress.connect(self.status.display)
        self.worker.finished.connect(self.finished_job)
        self.worker.start()

    def finished_job(self):
        job, self.worker = self.worker, None
        context, self.job_context = self.job_context, None
        receive, self.receive = self.receive, None
        self.simulate.setText("Simulate")
        for w in (self.load, self.scope, self.resolution, self.peak):
            w.setEnabled(True)
        self.status.display("")
        if context != self.context or not self.isVisible():
            return
        if job.error:
            self.detail.setText(job.error)
        else:
            receive(job.result)

    def loaded(self, report, *, autoplay):
        rows = report["dispatches"]
        self.timeline = self.slider.timeline = report["timeline"]
        self.l1_peak = report["l1_peak"]
        self.auto_gain = report["auto_gain"]
        self.change_style()
        recorded = report.get("recorded_only", 0)
        self.coverage = (
            f"{report['completed']} NoC · {recorded} recorded only · {len(self.timeline.missing)} unavailable"
            if recorded
            else f"{report['completed']}/{report['selected']} validated"
        )
        self.status.display(self.coverage)
        with QSignalBlocker(self.calls):
            for row in rows:
                if "timeline" in row:
                    key = row["event_id"], report["cycles_per_timestep"]
                    self.context.run.npe_timelines[key] = row
                suffix = ""
                if "recorded_only" in row:
                    suffix = " · CB only" if row["recorded_only"] == "cb" else " · kernel only"
                elif "error" in row:
                    suffix = " · unavailable"
                self.calls.addItem(f"#{row['dispatch_id']} · {short_op(row['operation'])}" + suffix)
        self.calls.setEnabled(True)
        self.slider.setEnabled(True)
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, min(MAX_POSITION, self.timeline.count - 1))
        self.seek(0 if autoplay else rows[0].get("first_cycle", 0))
        if autoplay and self.map.dispatch and self.timeline.count > 1:
            self.play.setChecked(True)

    def select_call(self, index):
        if index >= 0 and self.timeline:
            self.seek(self.timeline.offsets[index])

    def scrub(self, value):
        self.seek(round(value * (self.timeline.count - 1) / max(1, self.slider.maximum())))

    def seek(self, cycle, *, playing=False):
        if not playing:
            self.play.setChecked(False)
        timeline = self.timeline
        last = (
            nextafter(timeline.count, 0)
            if playing and self.loop.isChecked()
            else timeline.count - 1
        )
        self.position = min(max(0, cycle), last)
        index, local = timeline.locate(self.position)
        row = timeline.rows[index]
        with QSignalBlocker(self.slider):
            self.slider.setValue(
                round(int(self.position) * self.slider.maximum() / max(1, timeline.count - 1))
            )
        boundary = index != self.current
        if boundary:
            self.current = index
            with QSignalBlocker(self.calls):
                self.calls.setCurrentIndex(index)
            self.seeking = True
            try:
                self.selection.seek.emit(self.context.visible[row["event_id"]])
            finally:
                self.seeking = False
            self.map.present(None)
            history = timeline.histories.get(row["event_id"])
            if history is not None:
                try:
                    self.map.present(Dispatch(self.map.chip, row.get("timeline"), history))
                except (OSError, ValueError, KeyError) as exc:
                    self.detail.setText(str(exc))
            else:
                self.detail.setText(row["error"])
            self.controls.setEnabled(bool(self.map.dispatch))
        data = self.map.dispatch
        if not data:
            self.play.setChecked(False)
            self.changed.emit()
            return
        old = self.map.index
        self.map.present(data, local)
        n = self.map.index
        if n < len(data.frames) and local < row.get("end_cycle", 0):
            activity = f"{len(data.active(n))} in timestep · peak link {max(self.map.links.values(), default=0):.2f} B/cycle"
        elif "recorded_only" in row:
            activity = (
                "Recorded CB events" if row["recorded_only"] == "cb" else "Recorded kernel interval"
            )
        else:
            activity = "After last transfer"
        quality = "delivery estimate" if data.residency.estimated else "observed ranges"
        if not data.residency.history:
            quality = "no data observed"
        self.detail.setText(
            f"Cycle {int(self.position):,} / {timeline.count - 1:,} · #{row['dispatch_id']} +{int(local):,}"
            f" · {activity} · {quality}"
        )
        if not playing or old != n or boundary or self.map.selected:
            self.changed.emit()

    def playback(self, playing):
        self.play.setText("Pause" if playing else "Play")
        if playing:
            if self.position >= self.timeline.count - 1:
                self.seek(0, playing=True)
            self.last_time = monotonic()
            if self.play.isChecked():
                self.timer.start()
        else:
            self.timer.stop()
            if self.timeline and self.map.dispatch and self.position != int(self.position):
                self.seek(int(self.position))
            else:
                self.changed.emit()

    def tick(self):
        now = monotonic()
        target = self.position + (now - self.last_time) * self.speed.value()
        self.last_time = now
        target = self.timeline.stop_before_gap(self.position, target)
        if target >= self.timeline.count and self.loop.isChecked():
            target = self.timeline.stop_before_gap(-1, target % self.timeline.count)
        self.seek(target, playing=True)
        if self.position >= self.timeline.count - 1 and not self.loop.isChecked():
            self.play.setChecked(False)

    def advance(self, direction):
        self.seek(int(self.position) + direction)

    def transaction(self, direction):
        self.play.setChecked(False)
        while self.map.dispatch:
            offset = self.timeline.offsets[self.current]
            local = self.position - offset
            target = self.map.dispatch.transaction(local, direction)
            if target is not None:
                self.seek(offset + target)
                return
            nxt = self.current + direction
            if not 0 <= nxt < len(self.timeline.rows):
                return
            self.seek(self.timeline.offsets[nxt] if direction > 0 else offset - 1)
            if self.map.dispatch and int(self.map.cycle) in self.map.dispatch.starts:
                return

    def find_peak(self):
        if self.peaks is not None:
            self.jump_peak()
            return
        timeline, focus, chip = self.timeline, self.map.focus, self.map.chip

        def peaks(progress, cancelled):
            for i, row in enumerate(timeline.rows):
                if cancelled():
                    raise KeyboardInterrupt
                if "timeline" not in row:
                    continue
                progress(f"Peak · {i + 1}/{len(timeline.rows)}")
                data = Dispatch(chip, row["timeline"])
                data.filter(focus)
                for rate, start in data.peaks():
                    yield -rate, timeline.offsets[i] + start

        def receive(result):
            if focus == self.map.focus:
                self.peaks = result
                self.peak_index = 0
                self.jump_peak()

        self.launch(lambda progress, cancelled: nsmallest(100, peaks(progress, cancelled)), receive)

    def jump_peak(self):
        if not self.peaks:
            self.status.display("No link demand")
            return
        rate, cycle = self.peaks[self.peak_index]
        self.status.display(f"Peak {self.peak_index + 1}/{len(self.peaks)} · {-rate:.2f} B/cycle")
        self.peak_index = (self.peak_index + 1) % len(self.peaks)
        self.seek(cycle)

    def hideEvent(self, event):
        self.play.setChecked(False)
        if self.worker:
            self.worker.requestInterruption()
            self.detail.setText("Cancelled. Completed dispatches remain cached.")
        super().hideEvent(event)

    def shutdown(self):
        if self.worker:
            self.worker.requestInterruption()
            self.worker.wait()
