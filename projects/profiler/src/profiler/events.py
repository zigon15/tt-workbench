"""Values shared by the Python API, CLI and desktop capture thread."""

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import ClassVar

STATUS = {0: "completed", 1: "failed", 2: "mismatch", 130: "cancelled"}


@dataclass(frozen=True)
class Result:
    path: Path
    code: int

    @property
    def status(self):
        return STATUS[self.code]


@dataclass(frozen=True, kw_only=True)
class Event:
    event: ClassVar[str]
    model: str | None = None


@dataclass(frozen=True)
class Progress(Event):
    event = "progress"
    message: str
    phase: str | None = None
    step: int | None = None
    steps: int | None = None
    completed: int | None = None
    total: int | None = None


@dataclass(frozen=True)
class Activity(Event):
    event = "activity"
    stage: str
    elapsed_s: int
    idle_s: int
    peak_host_rss_bytes: int | None
    warning: bool


@dataclass(frozen=True)
class Resources(Event):
    event = "resources"
    sample: dict


@dataclass(frozen=True)
class Failure(Event):
    event = "error"
    message: str


@dataclass(frozen=True)
class PathEvent(Event):
    path: Path


@dataclass(frozen=True)
class Preparing(PathEvent):
    event = "preparing"


@dataclass(frozen=True)
class RunStarted(PathEvent):
    event = "run"


@dataclass(frozen=True)
class SuiteStarted(PathEvent):
    event = "suite"
    workers: int
    models: tuple[str, ...]
    rerun_path: Path | None = None


@dataclass(frozen=True)
class ModelStatus(Event):
    event = "model"
    status: str
    run_id: str | None = None
    elapsed_s: float | None = None
    error: str | None = None
    compilation: dict | None = None
    peak_host_rss_bytes: int | None = None
    reservation_gib: float | None = None


@dataclass(frozen=True)
class Report(PathEvent):
    event = "report"
    events: int
    attribution: dict
    numeric_pass: bool
    mock_dispatches: int | None = None
    training_quality: str | None = None


@dataclass(frozen=True)
class SuiteReport(PathEvent):
    event = "suite_report"
    status: str
    rerun_status: str | None = None


class Cancellation:
    """Request cancellation of a job or specific models, including queued ones."""

    def __init__(self):
        self._lock = RLock()
        self._names = set()

    def cancel(self, model=None):
        with self._lock:
            self._names.add(model)

    def __call__(self, model=None):
        with self._lock:
            return None in self._names or model in self._names
