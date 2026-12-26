"""Asynchronous bridge to the optional tt-profile executable."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
)

from .profile_dialog import ProfileDialog, arguments, saved_profile
from .profile_progress import CaptureProgress


def profiler_command():
    if not getattr(sys, "frozen", False) and importlib.util.find_spec("profiler") is not None:
        return [sys.executable, "-m", "profiler"]
    executable = shutil.which("tt-profile")
    return [executable] if executable else []


class CaptureLog(QDialog):
    def __init__(self, parent, stop):
        super().__init__(parent)
        self.setWindowTitle("Capture log")
        self.resize(560, 300)
        layout = QVBoxLayout(self)
        self.title = QLabel("Starting profiler…")
        self.title.setObjectName("heading")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.title)
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setMaximumBlockCount(1500)
        layout.addWidget(self.logs)
        row = QHBoxLayout()
        row.addStretch()
        self.cancel = QPushButton("Cancel capture")
        self.cancel.clicked.connect(stop)
        self.dismiss = QPushButton("Hide")
        self.dismiss.clicked.connect(self.hide)
        row.addWidget(self.cancel)
        row.addWidget(self.dismiss)
        layout.addLayout(row)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.read_logs)
        self.offsets = {}
        self.running = True

    def begin(self, path):
        self.logs.appendPlainText(str(path))
        self.offsets = {path / "logs" / name: 0 for name in ("worker.log", "tracy.log")}
        if self.isVisible():
            self.timer.start(400)

    def showEvent(self, event):
        super().showEvent(event)
        self.read_logs()
        if self.running:
            self.timer.start(400)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def read_logs(self):
        for path, offset in self.offsets.items():
            try:
                with path.open("rb") as stream:
                    stream.seek(max(offset, path.stat().st_size - 32768))
                    chunk = stream.read(32768)
                    self.offsets[path] = stream.tell()
            except OSError:
                continue
            if chunk:
                self.logs.appendPlainText(f"{path.name}: {chunk.decode(errors='replace').rstrip()}")

    def finish(self, message):
        self.running = False
        self.timer.stop()
        if self.isVisible():
            self.read_logs()
        self.title.setText(message)
        self.cancel.hide()
        self.dismiss.setText("Close")


class ProfileButton(QToolButton):
    """One job per window. Keep the existing trace usable during capture."""

    completed = Signal(int)

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.command = profiler_command()
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.readyReadStandardError.connect(self.read_errors)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.catalog = self.progress = self.action = self.path = None
        self.footer = CaptureProgress(self.show_progress, self.cancel)
        self.closing = self.cancelled = False
        self.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.setAccessibleName("New profile and run actions")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(self.primary)
        menu = QMenu(self)
        menu.aboutToShow.connect(self.actions)
        self.setMenu(menu)
        self.compact = False
        self.caption()

    def caption(self):
        title = {"options": "Loading…", "capture": "Profiling…"}.get(self.action, "New profile")
        self.setText(("…" if self.action else "＋") if self.compact else f"  {title}     ")
        self.setToolTip("Show capture log" if self.action == "capture" else "New profile · Ctrl+N")

    def actions(self):
        menu = self.menu()
        menu.clear()
        for title, action in [
            ("New profile…", "new"),
            ("Duplicate and edit…", "duplicate"),
            ("Run again", "again"),
        ]:
            entry = menu.addAction(title)
            entry.setEnabled(not self.action and (action == "new" or bool(self.host.run)))
            entry.triggered.connect(lambda _, key=action: self.configure(key))
        menu.addAction("View configuration…", self.inspect).setEnabled(bool(self.host.run))
        menu.addAction("Compare with…", self.compare).setEnabled(bool(self.host.run))
        if self.progress:
            menu.addAction("Capture log…", self.show_progress)

    def compare(self):
        from .compare_dialog import CompareDialog

        dialog = CompareDialog(self.host)
        dialog.exec()
        dialog.deleteLater()

    def inspect(self):
        dialog = QDialog(self.host)
        dialog.setWindowTitle("Run configuration")
        dialog.resize(540, 500)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit(json.dumps(self.host.run.meta, indent=2))
        text.setReadOnly(True)
        layout.addWidget(text)
        dialog.exec()
        dialog.deleteLater()

    def primary(self):
        if self.action == "capture":
            self.show_progress()
        elif not self.action:
            self.configure("new")

    def configure(self, mode):
        if not self.command:
            QMessageBox.information(
                self.host,
                "Profiler unavailable",
                "Install tt-profiler in the workspace or put tt-profile on PATH. Saved runs remain available.",
            )
            return
        self.mode = mode
        self.source = self.host.run.meta if mode != "new" else None
        if self.catalog:
            self.edit()
        else:
            self.start("options", ["options"])

    def edit(self):
        try:
            values = saved_profile(self.source) if self.source else None
            dialog = ProfileDialog(self.host, self.catalog, self.host.output, values)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self.host, "Cannot load profile", str(exc))
            return
        if self.mode == "again":
            dialog.submit()
            accepted = dialog.result()
        else:
            accepted = dialog.exec()
        if accepted:
            self.capture(dialog.configuration())
        elif self.mode == "again" and dialog.message.text():
            QMessageBox.warning(self.host, "Cannot run profile", dialog.message.text())
        dialog.deleteLater()

    def capture(self, values):
        if self.progress:
            self.progress.deleteLater()
        self.progress = CaptureLog(self.host, self.cancel)
        self.path = None
        self.cancelled = False
        self.report = None
        self.failure = ""
        self.footer.start(values)
        self.start("capture", [*arguments(values, self.host.output), "--json"])

    def start(self, action, args):
        self.action = action
        self.buffer = b""
        self.errors = ""
        self.caption()
        self.process.start(self.command[0], [*self.command[1:], *args])

    def show_progress(self):
        self.progress.show()
        self.progress.raise_()
        self.progress.activateWindow()

    def read_output(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        if self.action != "capture":
            return
        while b"\n" in self.buffer:
            line, _, self.buffer = self.buffer.partition(b"\n")
            try:
                data = json.loads(line)
            except ValueError:
                self.progress.logs.appendPlainText(line.decode(errors="replace"))
                continue
            event = data.get("event")
            if event == "run":
                self.path = Path(data["path"])
                self.progress.begin(self.path)
            elif event == "report":
                self.report = data
                self.progress.logs.appendPlainText(data["path"])
            elif event == "error":
                self.failure = self.failure or data["message"]
                self.progress.logs.appendPlainText(data["message"])
            elif event == "progress":
                # The raw log already contains the worker's step markers.
                if "phase" not in data:
                    self.progress.logs.appendPlainText(data["message"])
                if not self.cancelled:
                    self.footer.advance(data)
                    self.progress.title.setText(self.footer.phase.text())

    def read_errors(self):
        text = bytes(self.process.readAllStandardError()).decode(errors="replace")
        self.errors = (self.errors + text)[-4096:]
        if self.action == "capture" and text:
            self.progress.logs.appendPlainText(text.rstrip())

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.errors = self.process.errorString()
            self.finished(1, QProcess.ExitStatus.CrashExit)

    def cancel(self):
        if not self.action:
            return
        self.cancelled = True
        if self.progress and self.action == "capture":
            self.footer.cancelling()
            self.progress.cancel.setEnabled(False)
            self.progress.title.setText(self.footer.phase.text())
        self.process.terminate()

    def allow_close(self):
        if not self.action:
            return True
        if (
            self.action == "capture"
            and not self.cancelled
            and QMessageBox.question(
                self.host, "Capture in progress", "Cancel the capture and close Trace Explorer?"
            )
            != QMessageBox.StandardButton.Yes
        ):
            return False
        # The job may have finished while the confirmation was open.
        if not self.action:
            return True
        self.closing = True
        self.cancel()
        return False

    def finished(self, code, status):
        self.read_output()
        self.read_errors()
        action, self.action = self.action, None
        self.caption()
        if self.closing:
            QTimer.singleShot(0, self.host.close)
            return
        if action == "options":
            try:
                schema = json.loads(self.buffer)
                if code or schema.get("version") != 1:
                    raise ValueError("Unsupported profiler version")
            except (ValueError, AttributeError) as exc:
                QMessageBox.warning(self.host, "Cannot query profiler", self.errors or str(exc))
                return
            self.catalog = schema
            self.edit()
            return
        if status != QProcess.ExitStatus.NormalExit or not self.report or not self.path:
            code = 1
        if self.cancelled:
            code = 130
        self.footer.finish(code, self.failure or self.errors.strip())
        self.progress.finish(self.footer.phase.text())
        if self.path and not self.cancelled:
            self.host.refresh(self.path)
            if code and self.host.run:
                self.host.tabs.open_view("checks")
        self.completed.emit(code)
