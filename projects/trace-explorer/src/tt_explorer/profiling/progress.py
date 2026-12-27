"""Full-window progress and live logs for one profile capture."""

import re

from PySide6.QtCore import QElapsedTimer, Qt, QTimer
from PySide6.QtGui import QColor, QSyntaxHighlighter
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.ui.style import AMBER, BLUE, CONTROL, ERROR, SUB, TEAL, font


def failure_detail(error, profile):
    if "Reader indices buffer page size" in error and profile.get("backward") == "native":
        from profiler.api import catalog

        spec = catalog()["models"].get(profile.get("experiment"), {})
        if "matmul" not in spec.get("backward_paths", ()):
            return f"{error}\nUse the CPU backend to capture gradients."
        return f"{error}\nIn Runs, select Duplicate and edit → Backward path → matmul."
    if "noc_at_len_be=0" in error and profile.get("noc"):
        return (
            f"{error}\nNoC records may be incomplete. Check manifest.json for noc_firmware "
            "and verify the pinned TT-Sim and PJRT installation."
        )
    return error


class LogHighlight(QSyntaxHighlighter):
    error = re.compile(
        r"\b(?:TT_FATAL|fatal|critical|error|exception|traceback|\w+Error)\b", re.IGNORECASE
    )
    warning = re.compile(r"\bwarn(?:ing)?\b", re.IGNORECASE)

    def highlightBlock(self, text):
        if self.error.search(text):
            self.setFormat(0, len(text), QColor(ERROR))
        elif self.warning.search(text):
            self.setFormat(0, len(text), QColor(AMBER))


class CaptureProgress(QWidget):
    def __init__(self, cancel, open_partial):
        super().__init__()
        self.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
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
        self.activity = QLabel()
        row.addWidget(self.activity)
        self.cancel = QPushButton("Cancel capture")
        self.cancel.clicked.connect(cancel)
        row.addWidget(self.cancel)
        self.partial = QPushButton("Open partial trace")
        self.partial.clicked.connect(open_partial)
        row.addWidget(self.partial)
        self.queue = QTreeWidget()
        self.queue.setHeaderLabels(
            ["Model", "Status", "Stage", "Elapsed", "Last activity", "Peak host RSS", ""]
        )
        self.queue.setRootIsDecorated(False)
        self.queue.setAlternatingRowColors(True)
        self.queue.setMaximumHeight(260)
        self.queue.hide()
        layout.addWidget(self.queue)
        self.resources = QLabel()
        self.resources.setTextFormat(Qt.TextFormat.PlainText)
        self.resources.setWordWrap(True)
        self.resources.hide()
        layout.addWidget(self.resources)
        self.models = {}

        tools = QHBoxLayout()
        layout.addLayout(tools)
        title = QLabel("Logs")
        title.setObjectName("heading")
        tools.addWidget(title)
        tools.addStretch()
        self.follow = QCheckBox("Auto-scroll")
        self.follow.toggled.connect(self.scroll_to_end)
        tools.addWidget(self.follow)
        self.copy = QPushButton("Copy")
        self.copy.setToolTip("Copy the selection or all displayed logs")
        self.copy.clicked.connect(self.copy_logs)
        tools.addWidget(self.copy)
        self.clear = QPushButton("Clear")
        self.clear.setToolTip("Clear displayed logs. Saved files are unchanged.")
        tools.addWidget(self.clear)
        self.logs = QPlainTextEdit()
        self.logs.setAccessibleName("Capture logs")
        self.logs.setReadOnly(True)
        self.logs.setFont(font(12, mono=True))
        self.logs.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.logs.setMaximumBlockCount(5000)
        self.logs.verticalScrollBar().rangeChanged.connect(self.scroll_to_end)
        self.highlighter = LogHighlight(self.logs.document())
        self.clear.clicked.connect(self.logs.clear)
        layout.addWidget(self.logs, 1)
        self.offsets = {}
        self.clock = QElapsedTimer()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.timeout.connect(self.read_logs)

    def copy_logs(self):
        if self.logs.textCursor().hasSelection():
            self.logs.copy()
        else:
            QApplication.clipboard().setText(self.logs.toPlainText())

    def scroll_to_end(self):
        if self.follow.isChecked():
            bar = self.logs.verticalScrollBar()
            bar.setValue(bar.maximum())

    def append(self, text):
        bar = self.logs.verticalScrollBar()
        previous = bar.value()
        self.logs.appendPlainText(text.rstrip())
        if self.follow.isChecked():
            self.scroll_to_end()
        else:
            bar.setValue(previous)

    def begin(self, path):
        self.append(str(path))
        self.offsets.update(
            {
                path / "logs" / name: 0
                for name in ("fixtures.log", "worker.log", "tracy.log", "report.log")
            }
        )
        self.read_logs()

    def watch_build(self, path):
        self.offsets[path / "logs/build.log"] = 0

    def start_suite(self, event, cancel):
        for name in event.models:
            row = QTreeWidgetItem(self.queue, [name, "queued", ""])
            button = QPushButton("Cancel")
            button.clicked.connect(lambda _, key=name: cancel(key))
            self.queue.setItemWidget(row, 6, button)
            self.models[name] = row
        self.queue.setColumnWidth(0, 200)
        self.queue.setColumnWidth(2, 220)
        self.queue.setColumnWidth(5, 118)
        self.queue.show()
        self.workers = event.workers
        self.counts()

    def counts(self):
        states = [row.text(1) for row in self.models.values()]
        running, queued = states.count("running"), states.count("queued")
        done = len(states) - running - queued
        self.summary.setText(
            f"{running} running · {queued} queued · {done} finished · up to {self.workers} workers"
        )
        self.bar.setRange(0, len(states))
        self.bar.setValue(done)
        self.caption(f"{done} / {len(states)} models finished")

    def show_activity(self, event):
        idle = f"{event.idle_s}s ago"
        peak = (
            f"{event.peak_host_rss_bytes / 1024**2:.1f} MiB" if event.peak_host_rss_bytes else "—"
        )
        if event.warning:
            idle = "⚠ " + idle
        if event.model:
            row = self.models[event.model]
            row.setText(3, f"{event.elapsed_s}s")
            row.setText(4, idle)
            row.setToolTip(
                4,
                "No recent log activity. Capture continues."
                if event.warning
                else "Last observed progress or log change",
            )
            row.setText(5, peak)
        else:
            self.activity.setText(f"Last activity {idle} · Peak host RSS {peak}")
            self.activity.setStyleSheet(f"color: {AMBER}" if event.warning else "")

    def model_event(self, data):
        row = self.models[data.model]
        if data.event == "progress":
            text = (
                f"Step {data.step + 1}/{data.steps} · {data.phase}" if data.phase else data.message
            )
            row.setText(2, text)
            row.setToolTip(2, text)
            row.setText(4, "Now")
            return
        status = data.status
        row.setText(1, status)
        row.setText(2, data.error or "")
        row.setText(3, f"{data.elapsed_s:.1f}s" if data.elapsed_s is not None else "")
        row.setText(4, "")
        row.setToolTip(2, row.text(2))
        self.queue.itemWidget(row, 6).setEnabled(status in ("running", "queued"))
        self.counts()

    def read_logs(self, final=False):
        # Keep UI work bounded even when the compiler emits megabytes at once.
        for path, offset in self.offsets.items():
            try:
                with path.open("rb") as stream:
                    size = path.stat().st_size
                    if size < offset:
                        offset = 0
                    start = max(offset, size - 65536)
                    stream.seek(start)
                    chunk = stream.read(65536)
            except OSError:
                continue
            if not chunk:
                continue
            if start > offset:
                self.append(f"{path.name}: skipped {start - offset:,} bytes · full log on disk")
            # Leave a partial line for the next tick unless the buffer is full.
            end = chunk.rfind(b"\n") + 1
            if not final and len(chunk) < 65536:
                chunk = chunk[:end]
            self.offsets[path] = start + len(chunk)
            if chunk:
                prefix = f"{path.parents[1].name} / " if self.models else ""
                self.append(f"{prefix}{path.name}: {chunk.decode(errors='replace')}")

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
        self.activity.clear()
        self.resources.clear()
        self.resources.hide()
        self.queue.clear()
        self.queue.hide()
        self.models.clear()
        self.offsets.clear()
        self.logs.clear()
        self.follow.setChecked(True)
        self.profile = profile
        self.name = profile.get("name") or profile.get("experiment", "Suite")
        self.summary.setText(self.name)
        self.summary.setToolTip(self.name)
        self.last_phase = ""
        self.detail.hide()
        self.color(BLUE)
        self.bar.setRange(0, 0)
        self.caption("Starting profiler…")
        self.cancel.setEnabled(True)
        self.cancel.show()
        self.partial.hide()
        self.clock.start()
        self.tick()
        self.timer.start(500)
        self.logs.setFocus()

    def advance(self, event):
        text = event.message
        if event.phase:
            self.last_phase = f"Step {event.step + 1} / {event.steps} · {event.phase.capitalize()}"
            text = self.last_phase
        if event.completed is not None:
            done, total = event.completed, event.total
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

    def finish(self, code, error="", *, has_trace=False):
        self.timer.stop()
        self.read_logs(final=True)
        self.tick()
        self.cancel.hide()
        self.partial.setVisible(has_trace and code not in (0, 2))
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
        self.append(title)
