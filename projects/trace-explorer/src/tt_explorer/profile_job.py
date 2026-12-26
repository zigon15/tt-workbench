"""Asynchronous bridge to the optional tt-profile executable."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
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


class ProfileButton(QToolButton):
    """One job per window, with an inline capture page."""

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
        self.catalog = self.action = self.path = None
        self.progress = CaptureProgress(self.cancel, self.open_partial)
        self.closing = self.cancelled = False
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setObjectName("fileMenu")
        self.setText(" File ▾ ")
        self.setAccessibleName("File")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        menu = QMenu(self)
        self.saved = QMenu("Saved runs", menu)
        self.saved.aboutToShow.connect(self.populate_runs)
        menu.aboutToShow.connect(self.populate_menu)
        self.setMenu(menu)

    def populate_runs(self):
        self.saved.clear()
        for path, title in self.host.saved_runs.items():
            entry = self.saved.addAction(title.replace("&", "&&"))
            entry.setCheckable(True)
            entry.setChecked(self.host.run is not None and path == self.host.run.path)
            entry.triggered.connect(lambda _, folder=path: self.host.select_run(folder))

    def populate_menu(self):
        menu = self.menu()
        menu.clear()
        if self.action == "capture":
            menu.addAction("Cancel capture", self.cancel).setEnabled(not self.cancelled)
            return
        menu.addAction("Runs", self.host.show_runs)
        for title, action in [
            ("New profile…\tCtrl+N", "new"),
            ("Duplicate and edit…", "duplicate"),
            ("Run again", "again"),
        ]:
            entry = menu.addAction(title)
            entry.setEnabled(not self.action and (action == "new" or bool(self.host.run)))
            entry.triggered.connect(lambda _, key=action: self.configure(key))
        menu.addSeparator()
        menu.addAction("Open run folder…\tCtrl+O", self.host.open_folder)
        self.saved.setEnabled(bool(self.host.saved_runs))
        menu.addMenu(self.saved)
        menu.addAction("Reload runs", lambda: self.host.refresh(self.host.selected_path))
        menu.addSeparator()
        menu.addAction("View configuration…", self.inspect).setEnabled(bool(self.host.run))
        menu.addAction("Compare with…", self.compare).setEnabled(bool(self.host.run))

    def compare(self, baseline=None):
        from .compare_dialog import CompareDialog

        dialog = CompareDialog(self.host, baseline if isinstance(baseline, Path) else None)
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
        if not self.action:
            self.configure("new")

    def configure(self, mode, source=None):
        if self.action:
            return
        if not self.command:
            QMessageBox.information(
                self.host,
                "Profiler unavailable",
                "Install tt-profiler in the workspace or put tt-profile on PATH. Saved runs remain available.",
            )
            return
        self.mode = mode
        self.setText(" Loading… ")
        self.source = source or (self.host.run.meta if mode != "new" and self.host.run else None)
        # Fetch Git and build state on every launch, including Run again.
        self.start("options", ["options", "--output", str(self.host.output.resolve())])

    def edit(self):
        try:
            values = self.source
            if values and "profiles" not in values:
                values = saved_profile(values)
            dialog = ProfileDialog(self.host, self.catalog, self.host.output, values)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self.host, "Cannot load profile", str(exc))
            return
        if self.mode == "again" and dialog.submit_button.isEnabled():
            dialog.submit()
            accepted = dialog.result()
        else:
            accepted = dialog.exec()
        if accepted:
            self.capture(dialog.configuration(), allow_dirty=dialog.allow_dirty.isChecked())
        elif self.mode == "again" and dialog.message.text():
            QMessageBox.warning(self.host, "Cannot run profile", dialog.message.text())
        dialog.deleteLater()

    def capture(self, values, *, allow_dirty=False):
        if self.action:
            return
        self.path = None
        self.suite = None
        self.cancelled = False
        self.report = None
        self.failure = ""
        self.host.show_capture(values)
        args = [*arguments(values, self.host.output), "--json"]
        if allow_dirty:
            args.append("--allow-dirty")
        if "profiles" in values:
            args.append("--control-stdin")
        self.start("capture", args)
        if "profiles" in values:
            self.process.write((json.dumps(values) + "\n").encode())

    def start(self, action, args):
        self.action = action
        self.buffer = b""
        self.errors = ""
        self.process.start(self.command[0], [*self.command[1:], *args])

    def open_partial(self):
        if self.suite and not self.action:
            self.host.show_runs(self.suite)
        elif self.path and not self.action:
            self.host.refresh(self.path)

    def read_output(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        if self.action != "capture":
            return
        while b"\n" in self.buffer:
            line, _, self.buffer = self.buffer.partition(b"\n")
            try:
                data = json.loads(line)
            except ValueError:
                self.progress.append(line.decode(errors="replace"))
                continue
            event = data.get("event")
            model = data.get("model")
            if event == "suite":
                self.suite = Path(data["path"])
                self.progress.watch_build(self.suite)
                self.progress.start_suite(
                    data, lambda name: self.process.write((name + "\n").encode())
                )
            elif event == "preparing":
                self.progress.watch_build(Path(data["path"]))
            elif event == "model":
                self.progress.model_event(data)
            elif event == "suite_report":
                self.report = data
            elif event == "run":
                if not model:
                    self.path = Path(data["path"])
                self.progress.begin(Path(data["path"]))
            elif event == "report":
                self.report = data
                self.progress.append(data["path"])
            elif event == "error":
                self.failure = self.failure or data["message"]
                self.progress.append(f"{model}: {data['message']}" if model else data["message"])
            elif event == "progress":
                # The raw log already contains the worker's step markers.
                if "phase" not in data:
                    self.progress.append(data["message"])
                if model:
                    self.progress.model_event(data)
                elif not self.cancelled:
                    self.progress.advance(data)

    def read_errors(self):
        text = bytes(self.process.readAllStandardError()).decode(errors="replace")
        self.errors = (self.errors + text)[-4096:]
        if self.action == "capture" and text:
            self.progress.append(text)

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.errors = self.process.errorString()
            self.finished(1, QProcess.ExitStatus.CrashExit)

    def cancel(self):
        if not self.action:
            return
        self.cancelled = True
        if self.action == "capture":
            self.progress.cancelling()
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
        if self.closing:
            QTimer.singleShot(0, self.host.close)
            return
        if action == "options":
            self.setText(" File ▾ ")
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
        if self.buffer:
            self.progress.append(self.buffer.decode(errors="replace"))
            self.buffer = b""
        has_trace = (
            bool(self.suite) or self.path is not None and (self.path / "manifest.json").is_file()
        )
        if status != QProcess.ExitStatus.NormalExit or not self.report or not has_trace:
            code = 1
        if self.cancelled:
            code = 130
        self.progress.finish(code, self.failure or self.errors.strip(), has_trace=has_trace)
        if self.suite:
            self.host.show_runs(self.suite)
        elif code in (0, 2):
            self.host.refresh(self.path)
            if code == 2 and self.host.run:
                self.host.tabs.open_view("checks")
        self.completed.emit(code)
