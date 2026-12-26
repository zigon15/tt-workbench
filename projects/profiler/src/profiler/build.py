"""Verify and prepare the source stack once per job."""

import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from tt_trace.artifacts import METAL, OUTPUT, SIMULATOR, TOOLCHAINS, WORKSPACE, load, save

from .config import resolve
from .events import Progress
from .optimizations import supported
from .provenance import STACK, UPSTREAM, digest, inspect_sources, require_clean

STACK_SCRIPT = WORKSPACE / "scripts/stack.sh"
BUILD_RECORD = OUTPUT / "build/profile-stack.json"
PLUGIN = UPSTREAM / "tt-xla/build/pjrt_implementation/src/pjrt_plugin_tt.so"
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


def run_stage(folder, command, message, notify, cancelled, env=None, *, log_name="build"):
    if cancelled():
        raise KeyboardInterrupt
    notify(Progress(message))
    log = folder / "logs" / f"{log_name}.log"
    with log.open("a") as stream:
        print(message, file=stream, flush=True)
        with subprocess.Popen(
            command,
            env=env,
            cwd=WORKSPACE,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as proc:
            try:
                while proc.poll() is None:
                    if cancelled():
                        raise KeyboardInterrupt
                    try:
                        proc.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
    if proc.returncode:
        raise RuntimeError(f"{message} failed ({proc.returncode}); see {log}")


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
    if (
        previous.get("sources", {}).get("ttsim") != inputs["sources"]["ttsim"]
        or previous.get("sim_script") != inputs["sim_script"]
        or any(not actual.get(k) or saved.get(k) != actual[k] for k in sim)
        or actual["soc_descriptor.yaml"]
        != digest(UPSTREAM / "tt-metal/tt_metal/soc_descriptors/blackhole_140_arch.yaml")
    ):
        run_stage(
            folder, [sys.executable, "scripts/build_ttsim.py"], "Building TT-Sim", notify, cancelled
        )
    if previous != inputs or not actual or actual != saved:
        refresh = not previous or previous.get("requirements") == inputs["requirements"]
        run_stage(
            folder,
            ["bash", STACK_SCRIPT, "refresh" if refresh else "build"],
            "Building TT-Metal, TT-MLIR and TT-XLA",
            notify,
            cancelled,
        )
    return {"runtime": "source", "inputs": inputs, "artifacts": artifacts()}


def prepare_stack(folder, profiles, repos, notify, cancelled):
    first = profiles[0]
    if first.backend == "cpu":
        return {"runtime": "cpu"}
    record = ensure_stack(folder, repos, notify, cancelled)
    requested = {key for profile in profiles for key in profile.optimizations}
    if requested and (missing := requested - supported()):
        raise ValueError(f"Unsupported compiler options: {', '.join(sorted(missing))}")
    if not all(tool(name) for name in ("capture", "csvexport")):
        run_stage(
            folder, ["bash", "scripts/build_tracy.sh"], "Building Tracy tools", notify, cancelled
        )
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
    return {
        "runtime": record["runtime"],
        "build_id": identity,
        "plugin_sha256": record["artifacts"]["pjrt_plugin_tt.so"],
        "artifacts": record["artifacts"],
    }


def smoke_test(output, allow_dirty, notify):
    profile = resolve(output, {"backend": "ttsim"})
    with build_lock(True):
        repos, _ = inspect_sources(True, output)
        require_clean(repos, allow_dirty)
        folder = OUTPUT / "cache/smoke"
        (folder / "logs").mkdir(parents=True, exist_ok=True)
        (folder / "logs/container.id").unlink(missing_ok=True)
        info = prepare_stack(folder, [profile], repos, notify, lambda: False)
        if inspect_sources(True, output)[0] != repos:
            raise ValueError("Sources changed during smoke test")
        if info["runtime"] == "source":
            save(BUILD_RECORD, load(folder / "build.json"))
        notify(Progress(f"Blackhole addition passed · {info['runtime']} · {info['build_id'][:12]}"))
    return 0


def tool(name):
    for folder in (
        METAL / "build/tools/profiler/bin",
        TOOLCHAINS / "tracy",
    ):
        path = folder / f"tracy-{name}"
        if path.is_file():
            return path
    return shutil.which(f"tracy-{name}")
