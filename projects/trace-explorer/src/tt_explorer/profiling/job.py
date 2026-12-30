"""Run the optional Python profiler off the Qt event loop."""

from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import QMessageBox

from tt_explorer.profiling.dialog import ProfileDialog
from tt_explorer.profiling.progress import CaptureProgress
from tt_trace.artifacts import SuiteRerun, saved_profile
from tt_trace.campaigns import resource_summary


class CaptureThread(QThread):
    update = Signal(object)

    def __init__(self, output, request, allow_dirty, selection=None):
        super().__init__()
        from profiler.api import Cancellation

        self.output, self.request = output, request
        self.allow_dirty = allow_dirty
        self.selection = selection or {}
        self.cancelled = Cancellation()
        self.code = 1
        self.error = None

    def run(self):
        from profiler import workspace
        from profiler.api import run_profile

        try:
            # A history label alone does not require an isolated CPU worker.
            if workspace.isolated_default() and any(
                self.selection.get(key) for key in ("experimental", "revision", "snapshot")
            ):
                from profiler.interactive import run_managed

                result = run_managed(
                    self.request,
                    self.output,
                    self.update.emit,
                    self.cancelled,
                    dirty=self.allow_dirty,
                    **self.selection,
                )
                self.code = result.code
                return
            result = run_profile(
                self.request,
                output=self.output,
                on_progress=self.update.emit,
                cancelled=self.cancelled,
                allow_dirty=self.allow_dirty,
                purpose=self.selection.get("purpose"),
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

    def configure(self, mode, source=None, *, purpose=None):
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
            if mode == "rerun":
                self.capture(source)
                return
            if mode != "new" and source is None:
                source = self.host.run.meta
            if source and "profiles" not in source:
                purpose = purpose or source.get("provenance", {}).get("purpose")
                source = saved_profile(source)
            if mode == "again":
                self.capture(source, selection={"purpose": purpose} if purpose else None)
                return
            dialog = ProfileDialog(self.host, catalog(), self.host.output, source)
            try:
                if dialog.exec():
                    self.capture(
                        dialog.request,
                        allow_dirty=dialog.allow_dirty.isChecked(),
                        selection=dialog.selection,
                    )
            finally:
                dialog.deleteLater()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self.host, "Cannot load profile", str(exc))

    def capture(self, values, *, allow_dirty=False, selection=None):
        if self.thread_job:
            return
        if isinstance(values, SuiteRerun):
            request = values
            try:
                values = request.configuration(self.host.output)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                QMessageBox.warning(self.host, "Cannot rerun models", str(exc))
                return
        else:
            request = {"version": 1, **values}
        self.path = self.suite = None
        self.model_started = False
        self.failure = ""
        job = CaptureThread(self.host.output, request, allow_dirty, selection)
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
            self.progress.watch_build(update.rerun_path or update.path)
            self.progress.start_suite(update, self.thread_job.cancelled.cancel)
        elif update.event == "preparing":
            self.progress.watch_build(update.path)
        elif update.event == "model":
            self.progress.model_event(update)
        elif update.event == "resources":
            self.progress.resources.setText(resource_summary(update.sample))
            self.progress.resources.show()
        elif update.event == "activity":
            self.progress.show_activity(update)
        elif update.event == "run":
            if update.model:
                self.model_started = True
            else:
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
                self.capture(job.request, allow_dirty=True, selection=job.selection)
                return
            code = 130
        elif job.error:
            self.failure = str(job.error)
            self.progress.append(self.failure)
        self.thread_job = None
        has_trace = bool(self.suite or (self.path and (self.path / "manifest.json").is_file()))
        self.progress.finish(code, self.failure, has_trace=has_trace)
        # A failed build leaves the suite unchanged. Keep its diagnostics on
        # screen instead of returning immediately to the previous results.
        rerunning = isinstance(job.request, SuiteRerun)
        if self.suite and (not rerunning or self.model_started):
            self.host.show_runs(self.suite)
            if rerunning:
                self.host.runs_page.select_models(job.request.models)
        elif code in (0, 2):
            self.host.refresh(self.path)
            if code == 2 and self.host.run:
                self.host.tabs.open_view("checks")
        self.completed.emit(code)
