"""Verify and prepare the source stack once per job."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from tt_trace.artifacts import METAL, OUTPUT, SIMULATOR, TOOLCHAINS, WORKSPACE, load, save

from . import workspace
from .config import resolve
from .events import Progress
from .optimizations import ALL_OPTIONS, supported
from .patches import CACHE, fingerprint, prepare_sources, verify_stack
from .process import run_stage
from .provenance import (
    ALIGNED_ROOT,
    CRANK_ROOT,
    STACK,
    UPSTREAM,
    digest,
    inspect_sources,
    require_clean,
)

STACK_SCRIPT = WORKSPACE / "scripts/stack.sh"
BUILD_RECORD = OUTPUT / "build/profile-stack.json"
PLUGIN = UPSTREAM / "tt-xla/build/pjrt_implementation/src/pjrt_plugin_tt.so"
BACKEND = UPSTREAM / "tt-xla/python_package/tt_torch/backend/backend.py"
LIBS = UPSTREAM / "tt-xla/third_party/tt-mlir/install/lib"


def image_id(root):
    cmd = stack_command(root, "image")
    image = subprocess.run(cmd, cwd=WORKSPACE, capture_output=True, text=True, check=False)
    if image.returncode or not image.stdout.strip():
        raise ValueError(f"Cannot resolve TT-XLA image: {image.stderr.strip()}")
    return image.stdout.strip()


def build_inputs(repos, root=None):
    upstream = root / "upstream" if root else UPSTREAM
    return {
        "image": image_id(root or OUTPUT),
        "sources": {
            k: {f: v for f, v in repos[k].items() if f not in ("branch", "subject")} for k in STACK
        },
        "local_llvm": os.environ.get("LOCAL_LLVM", "0"),
        "stack_script": digest(STACK_SCRIPT),
        "sim_script": digest(WORKSPACE / "scripts/build_ttsim.py"),
        "requirements": digest(upstream / "tt-xla/python_package/requirements.txt"),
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
    local = BUILD_RECORD.with_suffix(".lock")
    paths = [local]
    if workspace.current() or (WORKSPACE / ".git").exists():
        common = workspace.common_dir(WORKSPACE)
        paths.insert(0, common / "tt-workbench-stack.lock")
        # A coordinator in the primary checkout may predate worktree support.
        primary = workspace.output_paths(common.parent)[0] / "build/profile-stack.lock"
        if primary != local and primary.exists():
            paths.insert(1, primary)
    with ExitStack() as locks:
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                raise ValueError("Linked TT stack lock")
            lock = locks.enter_context(path.open("a"))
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
    if root.is_relative_to(CRANK_ROOT):
        prefix = [] if root == CRANK_ROOT else ["--performance-stack", root]
        return ["bash", WORKSPACE / "scripts/crank.sh", *prefix, *args]
    aligned = root.is_relative_to(ALIGNED_ROOT)
    base = ALIGNED_ROOT if aligned else OUTPUT
    prefix = ["--aligned"] if aligned else []
    if root != base:
        prefix.extend(["--performance-stack", root])
    return ["bash", STACK_SCRIPT, *prefix, *args]


def stack_root(provenance):
    key = provenance.get("performance_stack")
    if provenance.get("runtime") == "crank":
        return CRANK_ROOT / "cache/performance" / key if key else CRANK_ROOT
    if provenance.get("stack") == "aligned":
        return ALIGNED_ROOT / "cache/performance" / key if key else ALIGNED_ROOT
    return CACHE / key if key else OUTPUT


def ensure_stack(folder, repos, notify, cancelled, patches=None, *, aligned=False):
    """Caller holds the build lock through the final worker's exit."""
    for key in ("TT_PJRT_PLUGIN_DIR", "TT_METAL_RUNTIME_ROOT"):
        if os.environ.get(key):
            raise ValueError(f"Unset {key} to verify the source build")
    base = ALIGNED_ROOT if aligned else OUTPUT
    simulator = (base / "toolchains/ttsim/blackhole" if aligned else SIMULATOR) / "libttsim.so"
    if Path(os.getenv("TT_METAL_SIMULATOR", simulator)).resolve() != simulator.resolve():
        raise ValueError("Unset TT_METAL_SIMULATOR to use the verified simulator")
    root = base
    if aligned:
        run_stage(
            folder,
            [sys.executable, "scripts/bootstrap.py", "--stack", "aligned", "--check"],
            "Verifying aligned TT-XLA pins",
            notify,
            cancelled,
        )
        inputs = build_inputs(repos, base)
        inputs.update(
            stack="aligned",
            lock=digest(WORKSPACE / "revisions.aligned.lock"),
            sfpi=repos["sfpi"]["commit"],
            tracy="0.14.1",
            image_digest="sha256:20b6b63039ae600ab46ede7b754f629d93208438d3338510e2be8a14eb2e13c4",
        )
    else:
        workspace.check_stack("reference")
        inputs = build_inputs(repos)
    if patches:
        root, trees = prepare_sources(folder, inputs, patches, notify, cancelled)
        inputs.update(performance_patches=patches, patched_trees=trees)
        inputs["requirements"] = digest(root / "upstream/tt-xla/python_package/requirements.txt")
    old = previous_build(root / "build/profile-stack.json") if root != OUTPUT else previous_build()
    previous = old.get("inputs", {})
    try:
        actual = artifacts(root) if root != OUTPUT else artifacts()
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
        if aligned:
            command.append("--aligned")
        if patches:
            command.extend(["--output", root])
        run_stage(folder, command, "Building TT-Sim", notify, cancelled)
    rebuild_stack = previous != inputs or not actual or actual != saved
    if rebuild_stack:
        refresh = not previous or previous.get("requirements") == inputs["requirements"]
        if patches and not previous:
            upstream = base / "upstream" if aligned else UPSTREAM
            refresh = inputs["requirements"] == digest(
                upstream / "tt-xla/python_package/requirements.txt"
            )
        run_stage(
            folder,
            stack_command(root, "refresh" if refresh else "build"),
            "Building TT-Metal, TT-MLIR and TT-XLA",
            notify,
            cancelled,
            {**os.environ, "TT_WORKBENCH_IMAGE": inputs["image"]},
        )
    if rebuild_stack or rebuild_sim:
        actual = artifacts(root) if root != OUTPUT else artifacts()
    record = {"runtime": "source", "inputs": inputs, "artifacts": actual}
    if aligned:
        from .crank_stack import BLACKHOLE_SHA256

        if actual["libttsim.so"] != BLACKHOLE_SHA256:
            raise ValueError("Aligned TT-XLA must use the same Blackhole binary as Crank")
        requirements = root / "upstream/tt-xla/build/aligned-requirements.lock"
        if not requirements.is_file():
            raise ValueError("Missing aligned Python fingerprint; rebuild the aligned stack")
        shutil.copyfile(requirements, folder / "aligned-requirements.lock")
        record["environment_sha256"] = digest(requirements)
        record["stack"] = "aligned"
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


def prepare_tracy(folder, notify, cancelled, *, stack="reference"):
    """Resolve host tools once per job. Only the version goes into run manifests."""
    if stack != "reference":
        directory = (CRANK_ROOT if stack == "crank" else ALIGNED_ROOT) / "toolchains/tracy"
        capture, export = directory / "tracy-capture", directory / "tracy-csvexport"
        memory = directory / "tracy-memory"
        if not all(t.is_file() for t in (capture, export, memory)):
            run_stage(
                folder,
                ["bash", "scripts/build_tracy.sh", stack],
                "Building Tracy 0.14.1 tools",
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
    expected = "0.13.3" if stack == "reference" else "0.14.1"
    if not version.startswith(f"tracy-capture {expected} "):
        raise ValueError(f"Unsupported Tracy version: {version}")
    return TracyTools(capture, export, tool("memory") if stack == "reference" else memory, version)


def prepare_stack(folder, profiles, repos, notify, cancelled, patches=None):
    if profiles[0].backend == "cpu":
        return {"runtime": "cpu"}, None
    if profiles[0].frontend == "crank":
        return prepare_crank(folder, repos, notify, cancelled, patches)
    aligned = profiles[0].stack == "aligned"
    if aligned:
        record = ensure_stack(folder, repos, notify, cancelled, patches, aligned=True)
    else:
        record = ensure_stack(folder, repos, notify, cancelled, patches)
    root = stack_root(record)
    requested = {key for profile in profiles for key in profile.optimizations}
    backend, plugin = (root / path.relative_to(OUTPUT) for path in (BACKEND, PLUGIN))
    knobs = {k for k in requested if ALL_OPTIONS[k].key.startswith("TT_WORKBENCH_")}
    if knobs:
        libs = root / LIBS.relative_to(OUTPUT)
        for lib in ("libTTMLIRCompiler.so", "libTTMLIRRuntime.so"):
            binary = (libs / lib).read_bytes()
            for k in knobs:
                if lib == "libTTMLIRRuntime.so" and k in (
                    "conv_shards",
                    "optimizer_beam",
                    "sdpa_precision",
                ):
                    continue
                if ALL_OPTIONS[k].key.encode() not in binary:
                    raise ValueError(f"Missing {k} in {lib}; check the selected patch sets")
            del binary
        requested -= knobs
    if requested and (missing := requested - supported(backend, plugin)):
        raise ValueError(f"Unsupported compiler options: {', '.join(sorted(missing))}")
    tracy = (
        prepare_tracy(folder, notify, cancelled, stack="aligned")
        if aligned
        else prepare_tracy(folder, notify, cancelled)
    )
    identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    env = os.environ.copy()
    command = stack_command(root, "check", folder)
    env.update(
        TT_WORKBENCH_IMAGE=record["inputs"]["image"],
        TMPDIR=str(folder / "logs"),
        PJRT_DEVICE="TT",
        TT_METAL_CACHE=str(OUTPUT / "cache/profiles" / identity / "smoke"),
    )
    run_stage(folder, command, "Checking Blackhole simulator", notify, cancelled, env)
    save(folder / "build.json", record)
    provenance = {
        "runtime": record["runtime"],
        "build_id": identity,
        "image": record["inputs"]["image"],
        "plugin_sha256": record["artifacts"]["pjrt_plugin_tt.so"],
        "artifacts": record["artifacts"],
    }
    if aligned:
        provenance["stack"] = "aligned"
        provenance["environment_sha256"] = record["environment_sha256"]
    if patches:
        provenance["performance_stack"] = root.name
        provenance["patched_trees"] = record["inputs"]["patched_trees"]
    return provenance, tracy


def patched_crank(folder, standard, patches, notify, cancelled):
    from .crank_stack import artifacts as crank_artifacts

    inputs = {
        "runtime": "crank",
        "base": fingerprint(standard),
        "sources": {
            k: {"commit": v["commit"], "dirty": False} for k, v in standard["sources"].items()
        },
    }
    root, trees = prepare_sources(folder, inputs, patches, notify, cancelled)
    receipt = root / "build/profile-stack.json"
    if not receipt.exists():
        run_stage(
            folder,
            stack_command(root, "refresh"),
            "Building isolated TT-Crank candidates",
            notify,
            cancelled,
            {**os.environ, "TT_WORKBENCH_IMAGE": standard["image"]},
        )
    verify_stack(root, trees)
    if (root / "image.id").read_text().strip() != standard["image"] or digest(
        root / "requirements.lock"
    ) != standard["requirements"]:
        raise ValueError("TT-Crank candidate environment differs from the verified build")
    record = {
        **standard,
        "performance_stack": root.name,
        "inputs": {**inputs, "performance_patches": patches, "patched_trees": trees},
        "artifacts": crank_artifacts(root),
    }
    if receipt.exists() and load(receipt) != record:
        raise ValueError("Cached TT-Crank candidate artifacts changed")
    return record


def prepare_crank(folder, repos, notify, cancelled, patches=None):
    from .crank_stack import crank_build

    record = crank_build(repos)
    if patches:
        record = patched_crank(folder, record, patches, notify, cancelled)
    root = stack_root(record)
    tracy = prepare_tracy(folder, notify, cancelled, stack="crank")
    identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    save(folder / "build.json", record)
    env = {
        **os.environ,
        "TT_METAL_CACHE": str(CRANK_ROOT / "cache" / identity / "smoke"),
        "TT_WORKBENCH_IMAGE": record["image"],
    }
    run_stage(
        folder,
        stack_command(root, "check", folder),
        "Checking TT-Crank on Blackhole TT-Sim",
        notify,
        cancelled,
        env,
    )
    provenance = {
        "runtime": "crank",
        "build_id": identity,
        "image": record["image"],
        "standard_fixes": record["standard_fixes"],
        "patched_trees": {name: source["tree"] for name, source in record["sources"].items()},
        "artifacts": record["artifacts"],
    }
    if patches:
        provenance["performance_stack"] = root.name
        provenance["patched_trees"] = record["inputs"]["patched_trees"]
        verify_stack(root, provenance["patched_trees"])
        save(root / "build/profile-stack.json", record)
    return provenance, tracy


def smoke_test(output, allow_dirty, notify, frontend="xla", stack=None):
    profile = resolve(output, {"backend": "ttsim", "frontend": frontend, "stack": stack})
    source_stack = profile.source_stack
    with build_lock(True):
        repos, _ = inspect_sources(source_stack, output)
        require_clean(repos, allow_dirty)
        root = stack_root({"runtime": frontend, "stack": profile.stack})
        folder = root / "cache/smoke"
        (folder / "logs").mkdir(parents=True, exist_ok=True)
        (folder / "logs/container.id").unlink(missing_ok=True)
        info, _ = prepare_stack(folder, [profile], repos, notify, lambda: False)
        if inspect_sources(source_stack, output)[0] != repos:
            raise ValueError("Sources changed during smoke test")
        if frontend == "xla":
            save(root / "build/profile-stack.json", load(folder / "build.json"))
        notify(Progress(f"Blackhole addition passed · {info['runtime']} · {info['build_id'][:12]}"))
    return 0
