"""Verify and prepare the source stack once per job."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from tt_trace.artifacts import METAL, OUTPUT, SIMULATOR, TOOLCHAINS, WORKSPACE, load, save

from .config import resolve
from .events import Progress
from .optimizations import OPTIONS, supported
from .patches import CACHE, prepare_sources, verify_stack
from .process import run_stage
from .provenance import CRANK_ROOT, STACK, UPSTREAM, digest, inspect_sources, require_clean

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


def artifacts(root=OUTPUT):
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
    return {p.name: digest(root / p.relative_to(OUTPUT)) for p in paths}


def previous_build(path=BUILD_RECORD):
    try:
        record = load(path)
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError):
        return {}


@contextmanager
def build_lock(tt, wait=None):
    if not tt:
        yield
        return
    BUILD_RECORD.parent.mkdir(parents=True, exist_ok=True)
    with BUILD_RECORD.with_suffix(".lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if wait is None:
                    raise ValueError(
                        "Another TT build or profiling job is using this stack"
                    ) from None
                wait()
                time.sleep(0.25)
        yield


def stack_command(root, *args):
    if root == CRANK_ROOT:
        return ["bash", WORKSPACE / "scripts/crank.sh", *args]
    prefix = ["--performance-stack", root] if root != OUTPUT else []
    return ["bash", STACK_SCRIPT, *prefix, *args]


def stack_root(provenance):
    if provenance.get("runtime") == "crank":
        return CRANK_ROOT
    key = provenance.get("performance_stack")
    return CACHE / key if key else OUTPUT


def ensure_stack(folder, repos, notify, cancelled, patches=None):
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
    root = OUTPUT
    if patches:
        root, trees = prepare_sources(folder, inputs, patches, notify, cancelled)
        inputs.update(performance_patches=patches, patched_trees=trees)
        inputs["requirements"] = digest(root / "upstream/tt-xla/python_package/requirements.txt")
    old = previous_build(root / "build/profile-stack.json") if patches else previous_build()
    previous = old.get("inputs", {})
    try:
        actual = artifacts(root) if patches else artifacts()
    except FileNotFoundError:
        actual = {}
    saved = old.get("artifacts", {})
    sim = ("libttsim.so", "soc_descriptor.yaml")
    rebuild_sim = (
        previous.get("sources", {}).get("ttsim") != inputs["sources"]["ttsim"]
        or previous.get("sim_script") != inputs["sim_script"]
        or any(not actual.get(k) or saved.get(k) != actual[k] for k in sim)
        or actual["soc_descriptor.yaml"]
        != digest(root / "upstream/tt-metal/tt_metal/soc_descriptors/blackhole_140_arch.yaml")
    )
    if rebuild_sim:
        command = [sys.executable, "scripts/build_ttsim.py"]
        if patches:
            command.extend(["--output", root])
        run_stage(folder, command, "Building TT-Sim", notify, cancelled)
    rebuild_stack = previous != inputs or not actual or actual != saved
    if rebuild_stack:
        refresh = not previous or previous.get("requirements") == inputs["requirements"]
        if patches and not previous:
            refresh = inputs["requirements"] == digest(
                UPSTREAM / "tt-xla/python_package/requirements.txt"
            )
        run_stage(
            folder,
            stack_command(root, "refresh" if refresh else "build"),
            "Building TT-Metal, TT-MLIR and TT-XLA",
            notify,
            cancelled,
        )
    if rebuild_stack or rebuild_sim:
        actual = artifacts(root) if patches else artifacts()
    record = {"runtime": "source", "inputs": inputs, "artifacts": actual}
    if patches:
        verify_stack(root, inputs["patched_trees"])
        record["performance_stack"] = root.name
    return record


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


def prepare_tracy(folder, notify, cancelled, *, crank=False):
    """Resolve host tools once per job. Only the version goes into run manifests."""
    if crank:
        directory = CRANK_ROOT / "toolchains/tracy"
        capture, export = directory / "tracy-capture", directory / "tracy-csvexport"
        if not capture.is_file() or not export.is_file():
            run_stage(
                folder,
                ["bash", "scripts/build_tracy.sh", "crank"],
                "Building Crank Tracy tools",
                notify,
                cancelled,
                {**os.environ, "JOBS": os.environ.get("JOBS", "2")},
            )
    else:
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
    expected = "0.14.1" if crank else "0.13.3"
    if not version.startswith(f"tracy-capture {expected} "):
        raise ValueError(f"Unsupported Tracy version: {version}")
    return TracyTools(capture, export, None if crank else tool("memory"), version)


def prepare_stack(folder, profiles, repos, notify, cancelled, patches=None):
    if profiles[0].backend == "cpu":
        return {"runtime": "cpu"}, None
    if profiles[0].frontend == "crank":
        return prepare_crank(folder, repos, notify, cancelled)
    record = ensure_stack(folder, repos, notify, cancelled, patches)
    root = stack_root(record)
    requested = {key for profile in profiles for key in profile.optimizations}
    backend, plugin = (root / path.relative_to(OUTPUT) for path in (BACKEND, PLUGIN))
    knobs = {k for k in requested if OPTIONS[k].key.startswith("TT_WORKBENCH_")}
    if knobs:
        libs = root / LIBS.relative_to(OUTPUT)
        for lib in ("libTTMLIRCompiler.so", "libTTMLIRRuntime.so"):
            binary = (libs / lib).read_bytes()
            for k in knobs:
                if lib == "libTTMLIRRuntime.so" and k in ("conv_shards", "optimizer_beam"):
                    continue
                if OPTIONS[k].key.encode() not in binary:
                    raise ValueError(f"Missing {k} in {lib}; check the selected patch sets")
            del binary
        requested -= knobs
    if requested and (missing := requested - supported(backend, plugin)):
        raise ValueError(f"Unsupported compiler options: {', '.join(sorted(missing))}")
    tracy = prepare_tracy(folder, notify, cancelled)
    identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    env = os.environ.copy()
    command = stack_command(root, "check", folder)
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
    if patches:
        provenance["performance_stack"] = root.name
        provenance["patched_trees"] = record["inputs"]["patched_trees"]
    return provenance, tracy


def prepare_crank(folder, repos, notify, cancelled):
    from .crank_stack import crank_build

    record = crank_build(repos)
    tracy = prepare_tracy(folder, notify, cancelled, crank=True)
    identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    save(folder / "build.json", record)
    env = {**os.environ, "TT_METAL_CACHE": str(CRANK_ROOT / "cache" / identity / "smoke")}
    run_stage(
        folder,
        stack_command(CRANK_ROOT, "check", folder),
        "Checking TT-Crank on Blackhole TT-Sim",
        notify,
        cancelled,
        env,
    )
    return {"runtime": "crank", "build_id": identity, "artifacts": record["artifacts"]}, tracy


def smoke_test(output, allow_dirty, notify, frontend="xla"):
    profile = resolve(output, {"backend": "ttsim", "frontend": frontend})
    source_stack = "crank" if frontend == "crank" else True
    with build_lock(True):
        repos, _ = inspect_sources(source_stack, output)
        require_clean(repos, allow_dirty)
        folder = stack_root({"runtime": frontend}) / "cache/smoke"
        (folder / "logs").mkdir(parents=True, exist_ok=True)
        (folder / "logs/container.id").unlink(missing_ok=True)
        info, _ = prepare_stack(folder, [profile], repos, notify, lambda: False)
        if inspect_sources(source_stack, output)[0] != repos:
            raise ValueError("Sources changed during smoke test")
        if frontend == "xla":
            save(BUILD_RECORD, load(folder / "build.json"))
        notify(Progress(f"Blackhole addition passed · {info['runtime']} · {info['build_id'][:12]}"))
    return 0
