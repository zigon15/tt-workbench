"""Record source state and select a verified runtime once per profiling job."""

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from tt_trace.artifacts import OUTPUT, SIMULATOR, WORKSPACE, load, save

UPSTREAM = OUTPUT / "upstream"
STACK = ("tt-xla", "tt-mlir", "tt-metal", "ttsim")
STACK_SCRIPT = WORKSPACE / "scripts/stack.sh"
BUILD_RECORD = OUTPUT / "build/profile-stack.json"
PLUGIN = UPSTREAM / "tt-xla/build/pjrt_implementation/src/pjrt_plugin_tt.so"
LIBS = UPSTREAM / "tt-xla/third_party/tt-mlir/install/lib"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(path, *args):
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", path, *args], capture_output=True, check=False
    )
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or f"Git failed in {path}")
    return result.stdout


def repository(path, exclude=()):
    if not (path / ".git").exists():
        raise ValueError(f"No Git checkout at {path}")
    sha, subject = (
        git(path, "log", "-1", "--format=%H%x00%s").decode(errors="replace").rstrip().split("\0", 1)
    )
    branch = git(path, "branch", "--show-current").decode(errors="replace").strip()
    paths = ["--", ".", *exclude]
    status = git(
        path, "status", "--porcelain=v1", "-z", "-uall", "--ignore-submodules=none", *paths
    )
    patch = b""
    changes = {}
    if status:
        patch = git(path, "diff", "--binary", "--no-ext-diff", "--submodule=diff", "HEAD", *paths)
        staged = git(path, "diff", "--cached", "--binary", "--no-ext-diff", *paths)
        untracked = {}
        for raw in git(path, "ls-files", "-oz", "--exclude-standard", *paths).split(b"\0"):
            if raw:
                file = path / os.fsdecode(raw)
                if file.is_symlink():
                    value = hashlib.sha256(os.fsencode(os.readlink(file))).hexdigest()
                elif file.is_file():
                    value = digest(file)
                else:
                    raise ValueError(f"Cannot fingerprint {file}")
                untracked[os.fsdecode(raw)] = value
        changes = {
            "patch_sha256": hashlib.sha256(patch).hexdigest(),
            "index_sha256": hashlib.sha256(staged).hexdigest(),
            "untracked": untracked,
        }
        # A submodule can have untracked inputs invisible in the parent diff.
        for line in status.split(b"\0"):
            if len(line) > 3 and line[2:3] == b" " and line[:2] != b"??":
                child = path / os.fsdecode(line[3:])
                if (child / ".git").exists():
                    changes.setdefault("submodules", {})[os.fsdecode(line[3:])] = repository(child)[
                        0
                    ]
    return {
        "commit": sha,
        "branch": branch or None,
        "subject": subject,
        "dirty": bool(status),
        **changes,
    }, patch


def inspect_sources(tt, output, *, preview=False):
    repos, patches = {}, {}
    for name in ("workbench", *(STACK if tt else ())):
        path = WORKSPACE if name == "workbench" else UPSTREAM / name
        exclude = []
        if output.resolve().is_relative_to(path):
            base = output.resolve().relative_to(path)
            exclude = [f":(exclude,literal){base / d}" for d in ("single", "suites")]
        try:
            repos[name], patches[name] = repository(path, exclude)
        except (OSError, ValueError) as exc:
            if not preview:
                raise
            repos[name] = {"error": str(exc)}
    return repos, patches


def dirty_names(repos):
    return [name for name, repo in repos.items() if repo.get("dirty")]


def require_clean(repos, allow_dirty):
    dirty = dirty_names(repos)
    if dirty and not allow_dirty:
        raise ValueError(f"Uncommitted changes in {', '.join(dirty)}. Commit or use --allow-dirty.")


def save_sources(folder, provenance, patches):
    save(folder / "provenance.json", provenance)
    for name, patch in patches.items():
        if patch:
            (folder / "patches").mkdir(exist_ok=True)
            (folder / f"patches/{name}.patch").write_bytes(patch)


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


def preview(output):
    repos, _ = inspect_sources(True, output, preview=True)
    try:
        cached = previous_build()
        current = (
            cached.get("inputs") == build_inputs(repos) and cached.get("artifacts") == artifacts()
        )
        state = "Source build verified" if current else "Build required before capture"
    except OSError:
        state = "Source build unavailable"
    return {"repositories": repos, "build": state}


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


def run_stage(folder, command, message, notify, cancelled, env=None):
    if cancelled():
        raise KeyboardInterrupt
    notify("progress", message=message)
    log = folder / "logs/build.log"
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


def wheel_info(python, inputs):
    """Only accept an explicitly selected wheel with matching build evidence."""
    if not python.is_file():
        raise ValueError(f"No TT interpreter at {python}")
    script = """
import importlib.metadata as m, json
d = m.distribution('pjrt-plugin-tt')
print(json.dumps([d.metadata['Summary'], str(d.locate_file('pjrt_plugin_tt'))]))
"""
    summary, location = json.loads(subprocess.check_output([python, "-c", script], timeout=20))
    commits = dict(part.split("=", 1) for part in summary.split(", ") if "=" in part)
    plugin = Path(location)
    evidence = plugin / "profile-build.json"
    if not evidence.is_file():
        return None
    record = load(evidence)
    for name, key in (
        ("tt-xla", "commit"),
        ("tt-mlir", "tt-mlir-commit"),
        ("tt-metal", "tt-metal-commit"),
    ):
        source = inputs["sources"][name]
        if source["dirty"] or source["commit"] != commits.get(key):
            return None
    if record.get("inputs") != inputs or record.get("plugin_sha256") != digest(
        plugin / "pjrt_plugin_tt.so"
    ):
        return None
    return {
        "runtime": "wheel",
        "plugin_build": summary,
        "plugin_sha256": record["plugin_sha256"],
        "inputs": inputs,
        "simulator_sha256": digest(SIMULATOR / "libttsim.so"),
    }


def ensure_stack(folder, repos, python, notify, cancelled):
    """Caller holds the build lock through the final worker's exit."""
    if python and not python.is_file():
        raise ValueError(f"No TT interpreter at {python}")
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
    if python:
        wheel = wheel_info(python, inputs)
        if wheel:
            return wheel
        notify("progress", message="Wheel does not match source; selecting the local stack")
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
