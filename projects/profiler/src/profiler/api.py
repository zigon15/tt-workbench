"""Python entry points for desktop and headless profiling."""

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from tt_trace.artifacts import DEFAULT_RUNS, SuiteRerun, saved_profile, suite_lock
from tt_trace.patches import patch_id

from .config import (
    DEFAULT_RAM_TARGET,
    Profile,
    catalog,
    default_workers,
    preset,
    resolve,
    resolve_suite_config,
)
from .events import Cancellation, Event, Progress, Result
from .optimizations import ALL_OPTIONS, OPTIONS, SNAPSHOT_OPTIONS
from .patches import normalize_selection
from .provenance import DirtySources

__all__ = [
    "Cancellation",
    "DirtySources",
    "Event",
    "Job",
    "ProfileRequest",
    "Progress",
    "Result",
    "SuiteRerun",
    "catalog",
    "resolve_job",
    "run_profile",
]


@dataclass(frozen=True, kw_only=True)
class ProfileRequest:
    experiment: str | None = None
    variant: str | None = None
    backend: str | None = None
    frontend: str | None = None
    stack: str | None = None
    execution: str | None = None
    name: str | None = None
    description: str | None = None
    size: int | None = None
    seed: int | None = None
    steps: int | None = None
    warmup: int | None = None
    backward: str | None = None
    precision: str | None = None
    reference: str | Path | None = None
    timeout: int | None = None
    tt_mode: str | None = None
    noc: bool | None = None
    device_timing: bool | None = None
    jit_diagnostics: bool | None = None
    probe_relu: str | None = None
    probe_batchnorm: str | None = None
    kernel_cache: str | None = None
    refresh_fixture: bool | None = None
    profiler_program_support_count: int | None = None
    atol: float | None = None
    rtol: float | None = None
    relative_l2: float | None = None
    optimizations: dict = field(default_factory=dict)

    def preset(self):
        values = {k: v for k, v in asdict(self).items() if v is not None}
        overrides = values.pop("optimizations")
        if overrides.keys() - OPTIONS.keys():
            raise ValueError("Unknown compiler optimization")
        if isinstance(self.reference, Path):
            values["reference"] = str(self.reference)
        return {"version": 1, **values, **overrides}


PROFILE_KEYS = {f.name for f in fields(ProfileRequest)} - {"optimizations"} | OPTIONS.keys()


@dataclass(frozen=True)
class Job:
    profiles: tuple[Profile, ...]
    suite: dict | None = None


def resolve_job(request: ProfileRequest | SuiteRerun | Mapping, output=DEFAULT_RUNS) -> Job:
    if isinstance(request, SuiteRerun):
        request = request.configuration(output)
    if isinstance(request, ProfileRequest):
        request = request.preset()
    if not isinstance(request, Mapping):
        raise TypeError("Expected a profile or suite")
    if "format" in request and "run_id" in request:
        request = saved_profile(request)
    if "profiles" in request:
        request = normalize_selection(request)
        profiles = resolve_suite_config(output, request)
        suite = {k: v for k, v in request.items() if k != "profiles"}
        if suite.get("adaptive_workers"):
            suite.setdefault("workers", default_workers(suite))
            suite.setdefault("ram_target", DEFAULT_RAM_TARGET)
        if "performance_patches" in suite and "patch_snapshot" not in suite:
            suite["performance_patches"] = list(map(patch_id, suite["performance_patches"]))
    else:
        profiles = [resolve(output, preset(request))]
        suite = None
    patches = (suite or {}).get("performance_patches", [])
    if (
        "crank-pool-indices" in patches
        and "crank-spatial-index" not in patches[: patches.index("crank-pool-indices")]
    ):
        raise ValueError(
            "Historical snapshots require crank-spatial-index before crank-pool-indices"
        )
    if (
        "sdpa-precision" in patches
        and "sdpa-config" not in patches[: patches.index("sdpa-precision")]
    ):
        raise ValueError("Historical snapshots require sdpa-config before sdpa-precision")
    if (
        "phase4-controls" in patches
        and "compiler-controls" not in patches[: patches.index("phase4-controls")]
    ):
        raise ValueError("Use --patch compiler-controls before --patch phase4-controls")
    for extension in ("ordered-gradients", "wide-forward"):
        if extension in patches and "training-forward" not in patches[: patches.index(extension)]:
            raise ValueError(
                f"Use --precision-patch training-forward before --precision-patch {extension}"
            )
    for profile in profiles:
        for key in profile.optimizations:
            if key in SNAPSHOT_OPTIONS and not (suite or {}).get("patch_snapshot"):
                raise ValueError(f"{key} requires a saved patch snapshot")
            patch = ALL_OPTIONS[key].requires_patch
            if patch and patch not in patches:
                raise ValueError(f"{key} requires a TT-Sim suite with --patch {patch}")
    return Job(tuple(profiles), suite)


def run_profile(
    request: ProfileRequest | SuiteRerun | Mapping,
    *,
    output: Path = DEFAULT_RUNS,
    on_progress: Callable[[Event], None] = lambda event: None,
    cancelled: Cancellation | None = None,
    allow_dirty: bool = False,
    purpose: str | None = None,
    investigation: str | None = None,
) -> Result:
    """Run synchronously. Suite callbacks may originate on parallel worker threads."""
    from tt_trace.history import purpose_id

    from . import workspace
    from .jobs import run_job

    purpose = purpose_id(purpose)

    if not workspace.current() and workspace.isolated_default():
        if isinstance(request, ProfileRequest):
            request = request.preset()
        rerun = isinstance(request, SuiteRerun)
        data = request.configuration(output) if rerun else request
        if (
            isinstance(data, Mapping)
            and any(
                isinstance(row, Mapping) and row.get("backend") == "ttsim"
                for row in data.get("profiles", [data])
            )
        ) or (rerun and workspace.suite_snapshot(output, request.suite_id)):
            from .interactive import run_managed

            return run_managed(
                request,
                output,
                on_progress,
                cancelled or Cancellation(),
                dirty=allow_dirty,
                purpose=purpose,
                investigation=investigation,
            )
    lock = suite_lock(request.folder(output)) if isinstance(request, SuiteRerun) else nullcontext()
    with lock as target:
        job = resolve_job(request, output)
        return run_job(
            output,
            job.profiles,
            on_progress,
            cancelled or Cancellation(),
            suite=job.suite,
            allow_dirty=allow_dirty,
            rerun=target,
            purpose=purpose,
            investigation=investigation,
        )
