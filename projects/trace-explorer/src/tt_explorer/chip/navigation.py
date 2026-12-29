"""Navigate filtered NoC commands, flows or equal windows of recorded issue ticks."""

from bisect import bisect_left
from operator import attrgetter

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget

from tt_explorer.ui.controls import MetricLabel, box, button, combo, label

MAX_POSITION = 2**31 - 1


class IssueWindows:
    """Keep absolute ticks in Python; only one-based window indices go to Qt."""

    def __init__(self, commands, width):
        self.commands = commands
        self.count = 0
        if not commands:
            return
        self.start = commands[0].timestamp
        self.stop = commands[-1].timestamp + 1
        span = self.stop - self.start
        # Auto gives at most 100 windows. Even very large gaps must fit a QSlider.
        self.width = max(width or (span + 99) // 100, (span - 1) // MAX_POSITION + 1)
        self.count = (span - 1) // self.width + 1

    def bounds(self, index):
        if not index:
            return self.start, self.stop
        start = self.start + (index - 1) * self.width
        return start, min(start + self.width, self.stop)

    def select(self, index):
        start, stop = self.bounds(index)
        key = attrgetter("timestamp")
        left = bisect_left(self.commands, start, key=key)
        right = bisect_left(self.commands, stop, lo=left, key=key)
        return self.commands[left:right]


class TrafficNavigation(QWidget):
    changed = Signal(int)

    def __init__(self, config, source_only, reset):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar, row = box(margin=4, spacing=5)
        self.mode = combo("Traffic navigation", 108)
        for name in ("Transfer", "Flow", "Time"):
            self.mode.addItem(name, name.lower())
        self.mode.setCurrentIndex(max(0, self.mode.findData(config.get("mode", "transfer"))))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.prev = button("prev", "Previous", lambda: self.step(-1))
        self.next = button("next", "Next", lambda: self.step(1))
        self.position = label("All")
        self.show_all = QPushButton("Show all")
        self.show_all.clicked.connect(lambda: self.slider.setValue(0))
        for widget in (
            self.mode,
            self.prev,
            self.next,
            self.slider,
            self.position,
            self.show_all,
            source_only,
            reset,
        ):
            row.addWidget(widget)
        layout.addWidget(bar)

        self.time_bar, row = box(margin=4, spacing=5)
        self.play = QPushButton("Play")
        self.play.setCheckable(True)
        self.play.setFixedWidth(66)
        self.play.setToolTip("Play issue windows. At 1×, advance four windows per second.")
        self.speed = combo("Playback speed", 85)
        for value in (0.25, 0.5, 1.0, 2.0, 4.0):
            self.speed.addItem(f"{value:g}×", value)
        self.speed.setCurrentIndex(max(0, self.speed.findData(config.get("speed", 1.0))))
        self.window_ticks = QSpinBox()
        self.window_ticks.setAccessibleName("Window width in issue ticks")
        self.window_ticks.setRange(0, MAX_POSITION)
        self.window_ticks.setSuffix(" ticks")
        self.window_ticks.setSpecialValueText("Auto")
        self.window_ticks.setValue(config.get("window_ticks", 0))
        self.window_ticks.setKeyboardTracking(False)
        self.window_ticks.setFixedWidth(118)
        self.time_range = MetricLabel()
        for widget in (self.play, self.speed, label("Window"), self.window_ticks):
            row.addWidget(widget)
        row.addWidget(self.time_range, 1)
        layout.addWidget(self.time_bar)
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.slider.setValue(self.slider.value() + 1))
        self.speed.currentIndexChanged.connect(self.set_speed)
        self.set_speed()
        self.play.toggled.connect(self.playback)
        self.slider.sliderPressed.connect(lambda: self.play.setChecked(False))
        self.slider.actionTriggered.connect(lambda: self.play.setChecked(False))
        self.slider.valueChanged.connect(self.changed)
        self.window_ticks.valueChanged.connect(self.resize_window)
        self.commands = []
        self.flows = []
        self.reset([], [])

    def settings(self):
        return {
            "mode": self.mode.currentData(),
            "speed": self.speed.currentData(),
            "window_ticks": self.window_ticks.value(),
        }

    def reset(self, commands, flows, pos=0):
        self.play.setChecked(False)
        self.commands, self.flows = commands, flows
        mode = self.mode.currentData()
        self.time_bar.setVisible(mode == "time")
        self.windows = IssueWindows(commands if mode == "time" else [], self.window_ticks.value())
        count = {"transfer": len(commands), "flow": len(flows), "time": self.windows.count}[mode]
        self.mode.setEnabled(bool(commands))
        self.mode.setToolTip(
            "Traffic navigation" if commands else "No NoC transfers in this selection."
        )
        self.speed.setEnabled(bool(self.windows.count))
        unit = "issue window" if mode == "time" else mode
        for widget, text in (
            (self.prev, f"Previous {unit}"),
            (self.next, f"Next {unit}"),
            (self.slider, f"{unit.capitalize()} index"),
        ):
            widget.setToolTip(text)
            widget.setAccessibleName(text)
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, count)
            self.slider.setValue(pos)
        self.slider.setEnabled(count > 0)
        self.play.setEnabled(self.windows.count > 0)
        self.time_range.display("")
        self.window_ticks.setEnabled(bool(self.windows.count))
        if self.windows.count:
            self.window_ticks.setToolTip(
                f"{self.windows.width:,} ticks per window. Auto uses up to 100 windows."
            )
        self.update_buttons()

    def update_buttons(self):
        pos, count = self.slider.value(), self.slider.maximum()
        self.position.setText(f"{pos or 'All'} / {count}")
        self.prev.setEnabled(pos > 0)
        self.next.setEnabled(pos < count)
        self.show_all.setEnabled(pos > 0)
        if not pos or pos == count:
            self.play.setChecked(False)

    def selection(self):
        self.update_buttons()
        pos = self.slider.value()
        if self.windows.count:
            first, stop = self.windows.bounds(pos)
            ticks = f"{first:,}–{stop - 1:,}" if stop > first + 1 else f"{first:,}"
            self.time_range.display(f"Issue ticks {ticks}", ticks)
            if pos:
                return self.windows.select(pos)
        if not pos:
            return self.commands
        if self.mode.currentData() == "flow":
            return self.flows[pos - 1].commands
        return self.commands[pos - 1 : pos]

    def resize_window(self):
        if not self.windows.count:
            return
        pos = self.slider.value()
        tick = self.windows.bounds(pos)[0]
        self.reset(self.commands, self.flows)
        if pos:
            self.slider.setValue((tick - self.windows.start) // self.windows.width + 1)
        else:
            self.changed.emit(0)

    def step(self, delta):
        self.play.setChecked(False)
        self.slider.setValue(self.slider.value() + delta)

    def set_speed(self):
        self.timer.setInterval(round(250 / self.speed.currentData()))

    def playback(self, playing):
        self.play.setText("Pause" if playing else "Play")
        if not playing:
            self.timer.stop()
            return
        if self.slider.value() in (0, self.slider.maximum()):
            self.slider.setValue(1)
        if self.slider.value() < self.slider.maximum():
            self.timer.start()
        else:
            self.play.setChecked(False)

    def hideEvent(self, event):
        self.play.setChecked(False)
        super().hideEvent(event)
