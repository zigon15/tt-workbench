"""Run the optional Python profiler off the Qt event loop."""

from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import QMessageBox

from tt_explorer.profiling.dialog import ProfileDialog
from tt_explorer.profiling.progress import CaptureProgress
from tt_trace.artifacts import saved_profile


class CaptureThread(QThread):
    update = Signal(object)

    def __init__(self, output, request, allow_dirty):
        super().__init__()
        from profiler.api import Cancellation

        self.output, self.request = output, request
        self.allow_dirty = allow_dirty
        self.cancelled = Cancellation()
        self.code = 1
        self.error = None

    def run(self):
        from profiler.api import run_profile

        try:
            result = run_profile(
                self.request,
                output=self.output,
                on_progress=self.update.emit,
                cancelled=self.cancelled,
                allow_dirty=self.allow_dirty,
            )
            self.code = result.code
        except Exception as exc:  # noqa: BLE001
            # Exceptions cannot propagate across a QThread boundary.
            self.error = exc


class CaptureController(QObject):
    started = Signal()
    completed = Signal(int)

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.thread_job = self.path = self.suite = None
        self.progress = CaptureProgress(self.cancel, self.open_partial)
        self.closing = False

    @property
    def action(self):
        return "capture" if self.thread_job else None

    @property
    def cancelled(self):
        return self.thread_job is not None and self.thread_job.cancelled()

    def primary(self):
        self.configure("new")

    def configure(self, mode, source=None):
        if self.thread_job:
            return
        try:
            from profiler.api import catalog
        except ImportError:
            QMessageBox.information(
                self.host,
                "Profiler unavailable",
                "Install tt-profiler in the same Python environment to capture runs. "
                "You can still browse and export saved runs.",
            )
            return
        try:
            if mode != "new" and source is None:
                source = self.host.run.meta
            if source and "profiles" not in source:
                source = saved_profile(source)
            if mode == "again":
                self.capture(source)
                return
            dialog = ProfileDialog(self.host, catalog(), self.host.output, source)
            try:
                if dialog.exec():
                    self.capture(dialog.configuration(), allow_dirty=dialog.allow_dirty.isChecked())
            finally:
                dialog.deleteLater()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self.host, "Cannot load profile", str(exc))

    def capture(self, values, *, allow_dirty=False):
        if self.thread_job:
            return
        self.path = self.suite = None
        self.failure = ""
        job = CaptureThread(self.host.output, {"version": 1, **values}, allow_dirty)
        self.thread_job = job
        job.update.connect(self.receive)
        job.finished.connect(self.finished)
        self.host.show_capture(values)
        self.started.emit()
        job.start()

    @Slot(object)
    def receive(self, update):
        if update.event == "suite":
            self.suite = update.path
            self.progress.watch_build(update.path)
            self.progress.start_suite(update, self.thread_job.cancelled.cancel)
        elif update.event == "preparing":
            self.progress.watch_build(update.path)
        elif update.event == "model":
            self.progress.model_event(update)
        elif update.event == "run":
            if not update.model:
                self.path = update.path
            self.progress.begin(update.path)
        elif update.event == "report":
            self.progress.append(str(update.path))
        elif update.event == "error":
            self.failure = self.failure or update.message
            prefix = f"{update.model}: " if update.model else ""
            self.progress.append(prefix + update.message)
        elif update.event == "progress":
            if not update.phase:
                self.progress.append(update.message)
            if update.model:
                self.progress.model_event(update)
            elif not self.cancelled:
                self.progress.advance(update)

    def open_partial(self):
        if self.suite and not self.thread_job:
            self.host.show_runs(self.suite)
        elif self.path and not self.thread_job:
            self.host.refresh(self.path)

    def cancel(self):
        if self.thread_job:
            self.thread_job.cancelled.cancel()
            self.progress.cancelling()

    def allow_close(self):
        if not self.thread_job:
            return True
        if (
            not self.cancelled
            and QMessageBox.question(
                self.host, "Capture in progress", "Cancel the capture and close Trace Explorer?"
            )
            != QMessageBox.StandardButton.Yes
        ):
            return False
        if not self.thread_job:
            return True
        self.closing = True
        self.cancel()
        return False

    @Slot()
    def finished(self):
        from profiler.api import DirtySources

        job = self.thread_job
        job.wait()
        job.deleteLater()
        if self.closing:
            self.thread_job = None
            self.progress.timer.stop()
            QTimer.singleShot(0, self.host.close)
            return
        code = job.code
        if isinstance(job.error, DirtySources) and not job.allow_dirty and not job.cancelled():
            answer = QMessageBox.question(
                self.host,
                "Uncommitted changes",
                f"{job.error}\nRecord tracked diffs and untracked fingerprints for this run?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes and not self.closing:
                self.thread_job = None
                self.capture(job.request, allow_dirty=True)
                return
            code = 130
        elif job.error:
            self.failure = str(job.error)
            self.progress.append(self.failure)
        self.thread_job = None
        has_trace = bool(self.suite or (self.path and (self.path / "manifest.json").is_file()))
        self.progress.finish(code, self.failure, has_trace=has_trace)
        if self.suite:
            self.host.show_runs(self.suite)
        elif code in (0, 2):
            self.host.refresh(self.path)
            if code == 2 and self.host.run:
                self.host.tabs.open_view("checks")
        self.completed.emit(code)
