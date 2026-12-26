"""Persistent capture status, independent of the trace currently being inspected."""

from PySide6.QtCore import QElapsedTimer, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .style import AMBER, BLUE, CONTROL, ERROR, SUB, TEAL


def failure_detail(error, profile):
    if "Reader indices buffer page size" in error and profile.get("backward") == "native":
        return f"{error}\nTry New profile → Duplicate and edit → Backward path → matmul."
    if "noc_at_len_be=0" in error and profile.get("noc"):
        return f"{error}\nTry duplicating the profile with Capture NoC traffic turned off."
    return error


class CaptureProgress(QWidget):
    def __init__(self, logs, cancel):
        super().__init__()
        self.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(4)
        track = QGridLayout()
        layout.addLayout(track)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(26)
        track.addWidget(self.bar, 0, 0)
        # Styles can suppress QProgressBar text in busy mode. Keep the phase
        # centered over the entire track, including during initialization.
        self.phase = QLabel()
        self.phase.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.phase.setTextFormat(Qt.TextFormat.PlainText)
        self.phase.setObjectName("metric")
        self.phase.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        track.addWidget(self.phase, 0, 0)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail.setWordWrap(True)
        self.detail.setMaximumHeight(4 * self.detail.fontMetrics().lineSpacing())
        self.detail.setStyleSheet(f"color: {ERROR}")
        layout.addWidget(self.detail)
        row = QHBoxLayout()
        row.setSpacing(9)
        layout.addLayout(row)
        self.elapsed = QLabel()
        self.elapsed.setObjectName("metric")
        row.addWidget(self.elapsed)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setObjectName("sub")
        self.summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.summary, 1)
        self.logs = QPushButton("Logs")
        self.logs.clicked.connect(logs)
        row.addWidget(self.logs)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(cancel)
        row.addWidget(self.cancel)
        self.dismiss = QPushButton("Dismiss")
        self.dismiss.clicked.connect(self.hide)
        row.addWidget(self.dismiss)
        self.clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)

    def tick(self):
        minutes, seconds = divmod(self.clock.elapsed() // 1000, 60)
        self.elapsed.setText(f"{minutes:02d}:{seconds:02d} elapsed")

    def caption(self, text):
        self.phase.setText(text)
        self.bar.setAccessibleName(text)

    def color(self, accent):
        fill = QColor(accent).darker(230).name()
        self.bar.setStyleSheet(
            f"QProgressBar {{ background: {CONTROL}; border: 1px solid {accent}; border-radius: 4px; }}"
            f"QProgressBar::chunk {{ background: {fill}; border-radius: 3px; }}"
        )

    def start(self, profile):
        self.profile = profile
        self.name = profile.get("name") or profile["experiment"]
        self.summary.setText(self.name)
        self.summary.setToolTip(self.name)
        self.last_phase = ""
        self.detail.hide()
        self.color(BLUE)
        self.bar.setRange(0, 0)
        self.caption("Starting profiler…")
        self.cancel.setEnabled(True)
        self.cancel.show()
        self.dismiss.hide()
        self.clock.start()
        self.tick()
        self.timer.start(500)
        self.show()

    def advance(self, event):
        text = event["message"]
        if "phase" in event:
            self.last_phase = (
                f"Step {event['step'] + 1} / {event['steps']} · {event['phase'].capitalize()}"
            )
            text = self.last_phase
        if "completed" in event:
            done, total = event["completed"], event["total"]
            self.summary.setText(f"{self.name}   ·   {done} / {total} phases complete")
            # The first call includes lazy compilation. Animate while no phase
            # has finished, then advance only at synchronized phase boundaries.
            if done:
                self.bar.setRange(0, total)
                self.bar.setValue(done)
        self.caption(text)

    def cancelling(self):
        self.cancel.setEnabled(False)
        self.caption("Cancelling capture…")

    def finish(self, code, error=""):
        self.timer.stop()
        self.tick()
        self.cancel.hide()
        self.dismiss.show()
        if code in (0, 2):
            self.bar.setRange(0, 1)
            self.bar.setValue(1)
        elif not self.bar.maximum():
            self.bar.setRange(0, 1)
            self.bar.setValue(0)
        title, accent = {
            0: ("Capture completed", TEAL),
            2: ("Numerical mismatch · inspect Checks", AMBER),
            130: ("Capture cancelled", SUB),
        }.get(code, ("Capture failed", ERROR))
        if code not in (0, 2, 130):
            if self.last_phase and self.bar.value() < self.bar.maximum():
                title += f" · {self.last_phase}"
            message = failure_detail(error or "See Logs for details.", self.profile)
            self.detail.setText(message)
            self.detail.setToolTip(message)
            self.detail.show()
        self.color(accent)
        self.caption(title)
