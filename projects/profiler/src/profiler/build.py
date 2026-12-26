"""Verify and prepare the source stack once per job."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from tt_trace.artifacts import METAL, OUTPUT, SIMULATOR, TOOLCHAINS, WORKSPACE, load, save

from .config import resolve
from .events import Progress
from .optimizations import supported
from .process import run_stage
from .provenance import STACK, UPSTREAM, digest, inspect_sources, require_clean

STACK_SCRIPT = WORKSPACE / "scripts/stack.sh"
BUILD_RECORD = OUTPUT / "build/profile-stack.json"
PLUGIN = UPSTREAM / "tt-xla/build/pjrt_implementation/src/pjrt_plugin_tt.so"
BACKEND = UPSTREAM / "tt-xla/python_package/tt_torch/backend/backend.py"
LIBS = UPSTREAM / "tt-xla/third_party/tt-mlir/install/lib"


def build_inputs(repos):
    return {
        "sources": {
            k: {f: v for f, v in repos[k].items() if f not in ("branch", "subject")} for k in STACK
        },
        "local_llvm": os.environ.get("LOCAL_LLVM", "0"),
        "stack_script": digest(STACK_SCRIPT),
        "sim_script": digest(WORKSPACE / "scripts/build_ttsim.py"),
        "requirements": digest(UPSTREAM / "tt-xla/python_package/requirements.txt"),
        "flags": {"TTMLIR_ENABLE_PERF_TRACE": True, "TT_RUNTIME_DEBUG": True},
    }


def artifacts():
    paths = [PLUGIN, SIMULATOR / "libttsim.so", SIMULATOR / "soc_descriptor.yaml"]
    paths.extend(
        LIBS / name
        for name in (
            "libTTMLIRCompiler.so",
            "libTTMLIRRuntime.so",
            "libtt_metal.so",
            "libtt-umd.so",
            "libtracy.so",
            "_ttnncpp.so",
            "libtt_stl.so",
        )
    )
    return {p.name: digest(p) for p in paths}


def previous_build():
    try:
        record = load(BUILD_RECORD)
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError):
        return {}


@contextmanager
def build_lock(tt):
    if not tt:
        yield
        return
    BUILD_RECORD.parent.mkdir(parents=True, exist_ok=True)
    with BUILD_RECORD.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another TT build or profiling job is using this stack") from None
        yield


def ensure_stack(folder, repos, notify, cancelled):
    """Caller holds the build lock through the final worker's exit."""
    for key in ("TT_PJRT_PLUGIN_DIR", "TT_METAL_RUNTIME_ROOT"):
        if os.environ.get(key):
            raise ValueError(f"Unset {key} to verify the source build")
    if (
        Path(os.getenv("TT_METAL_SIMULATOR", SIMULATOR / "libttsim.so")).resolve()
        != (SIMULATOR / "libttsim.so").resolve()
    ):
        raise ValueError("Unset TT_METAL_SIMULATOR to use the verified simulator")
    inputs = build_inputs(repos)
    old = previous_build()
    previous = old.get("inputs", {})
    try:
        actual = artifacts()
    except FileNotFoundError:
        actual = {}
    saved = old.get("artifacts", {})
    sim = ("libttsim.so", "soc_descriptor.yaml")
    rebuild_sim = (
        previous.get("sources", {}).get("ttsim") != inputs["sources"]["ttsim"]
        or previous.get("sim_script") != inputs["sim_script"]
        or any(not actual.get(k) or saved.get(k) != actual[k] for k in sim)
        or actual["soc_descriptor.yaml"]
        != digest(UPSTREAM / "tt-metal/tt_metal/soc_descriptors/blackhole_140_arch.yaml")
    )
    if rebuild_sim:
        run_stage(
            folder, [sys.executable, "scripts/build_ttsim.py"], "Building TT-Sim", notify, cancelled
        )
    rebuild_stack = previous != inputs or not actual or actual != saved
    if rebuild_stack:
        refresh = not previous or previous.get("requirements") == inputs["requirements"]
        run_stage(
            folder,
            ["bash", STACK_SCRIPT, "refresh" if refresh else "build"],
            "Building TT-Metal, TT-MLIR and TT-XLA",
            notify,
            cancelled,
        )
    if rebuild_stack or rebuild_sim:
        actual = artifacts()
    return {"runtime": "source", "inputs": inputs, "artifacts": actual}


@dataclass(frozen=True)
class TracyTools:
    capture: Path
    csvexport: Path
    memory: Path | None
    version: str


def tool(name):
    for folder in (METAL / "build/tools/profiler/bin", TOOLCHAINS / "tracy"):
        path = folder / f"tracy-{name}"
        if path.is_file():
            return path
    installed = shutil.which(f"tracy-{name}")
    return Path(installed) if installed else None


def prepare_tracy(folder, notify, cancelled):
    """Resolve host tools once per job. Only the version goes into run manifests."""
    capture, export = tool("capture"), tool("csvexport")
    if not capture or not export:
        run_stage(
            folder, ["bash", "scripts/build_tracy.sh"], "Building Tracy tools", notify, cancelled
        )
        capture, export = tool("capture"), tool("csvexport")
        if not capture or not export:
            raise ValueError("Tracy tools missing. Run tt-profile build tracy")
    result = subprocess.run(
        [capture, "--help"], check=False, capture_output=True, text=True, timeout=10
    )
    version = result.stdout.partition("\n")[0]
    if not version.startswith("tracy-capture 0.13.3 "):
        raise ValueError(f"Unsupported Tracy version: {version}")
    return TracyTools(capture, export, tool("memory"), version)


def prepare_stack(folder, profiles, repos, notify, cancelled):
    if profiles[0].backend == "cpu":
        return {"runtime": "cpu"}, None
    record = ensure_stack(folder, repos, notify, cancelled)
    requested = {key for profile in profiles for key in profile.optimizations}
    if requested and (missing := requested - supported(BACKEND, PLUGIN)):
        raise ValueError(f"Unsupported compiler options: {', '.join(sorted(missing))}")
    tracy = prepare_tracy(folder, notify, cancelled)
    identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    env = os.environ.copy()
    command = ["bash", STACK_SCRIPT, "check", folder]
    env.update(
        TMPDIR=str(folder / "logs"),
        PJRT_DEVICE="TT",
        TT_METAL_CACHE=str(OUTPUT / "cache/profiles" / identity / "smoke"),
    )
    run_stage(folder, command, "Checking Blackhole simulator", notify, cancelled, env)
    save(folder / "build.json", record)
    provenance = {
        "runtime": record["runtime"],
        "build_id": identity,
        "plugin_sha256": record["artifacts"]["pjrt_plugin_tt.so"],
        "artifacts": record["artifacts"],
    }
    return provenance, tracy


def smoke_test(output, allow_dirty, notify):
    profile = resolve(output, {"backend": "ttsim"})
    with build_lock(True):
        repos, _ = inspect_sources(True, output)
        require_clean(repos, allow_dirty)
        folder = OUTPUT / "cache/smoke"
        (folder / "logs").mkdir(parents=True, exist_ok=True)
        (folder / "logs/container.id").unlink(missing_ok=True)
        info, _ = prepare_stack(folder, [profile], repos, notify, lambda: False)
        if inspect_sources(True, output)[0] != repos:
            raise ValueError("Sources changed during smoke test")
        save(BUILD_RECORD, load(folder / "build.json"))
        notify(Progress(f"Blackhole addition passed · {info['runtime']} · {info['build_id'][:12]}"))
    return 0
