"""Generate common CPU inputs and coordinate the compiler, simulator and trace tools."""

import hashlib
import inspect
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

import torch

from tt_experiments import MODELS, make_model
from tt_trace.artifacts import METAL, SIMULATOR, TOOLCHAINS, load, new_run, run_id, save
from tt_trace.artifacts import WORKSPACE as ROOT

from .config import TOLERANCES  # noqa: F401 - existing public import
from .op_model import prepare_runtime, runtime_root
from .optimizations import supported
from .provenance import STACK_SCRIPT
from .tensors import fingerprint, read_tensors


def fixture_and_reference(experiment, seed, size, reference=None, *, forward_only=None):
    model_type = MODELS[experiment]
    if size not in model_type.sizes:
        raise ValueError(f"{experiment} supports --size {model_type.sizes}")
    meta = load(reference / "manifest.json") if reference else None
    if forward_only is None:
        forward_only = (meta.get("backward") if meta else model_type.backward_paths[0]) == "none"
    torch.manual_seed(seed)
    model = make_model(experiment, size).train(not forward_only)
    if reference:
        if meta["backend"] != "cpu" or meta["experiment"] != experiment:
            raise ValueError("Reference must be a CPU run of the selected experiment")
        if (meta.get("backward") == "none") != forward_only:
            raise ValueError("Reference and candidate must use the same training or inference mode")
        fixture = read_tensors(reference / "inputs/fixture.pt")
        if fingerprint(fixture) != meta["fixture_sha256"]:
            raise ValueError("Reference inputs have changed since capture")
        model.load_state_dict({k: fixture[k] for k in model.state_dict()})
    else:
        batch = 1 if forward_only else model.training_batch_size
        shape = (size,) if getattr(model, "vector", False) else (model.input_channels, size, size)
        x = torch.randn(batch, *shape)
        # Preserve the original BatchNorm buffers across eager reference execution.
        fixture = {**model.state_dict(), "x": x}
        if not forward_only:
            fixture.update({k: v.clone() for k, v in model.named_buffers()})
    if forward_only:
        with torch.no_grad():
            return fixture, {"y": model(fixture["x"])}
    # Match the isolated worker's reduction order. Small BatchNorm differences
    # at batch two can grow substantially through the residual blocks.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        x = fixture["x"].clone().requires_grad_()
        y = model(x)
        if not reference:
            fixture["dy"] = torch.randn_like(y)
        y.backward(fixture["dy"])
    finally:
        torch.set_num_threads(threads)
    expected = {"y": y.detach(), "x.grad": x.grad}
    expected.update({f"{k}.grad": v.grad for k, v in model.named_parameters()})
    return fixture, expected


def prepare(output, profile, *, run=None, provenance=None):
    experiment, backend = profile.experiment, profile.backend
    reference, seed, size = profile.reference, profile.seed, profile.size
    fixture, expected = fixture_and_reference(
        experiment, seed, size, reference, forward_only=profile.backward == "none"
    )
    run = run or new_run(output, experiment, backend)
    torch.save(fixture, run / "inputs/fixture.pt")
    torch.save(expected, run / "inputs/eager.pt")
    cfg = {
        "format": 1,
        "profile": profile.preset(),
        "run_id": run_id(run),
        "provenance": provenance or {},
        "experiment": experiment,
        "backend": backend,
        "steps": profile.steps + profile.warmup,
        "measured_steps": profile.steps,
        "warmup": profile.warmup,
        "input_shape": list(fixture["x"].shape),
        "seed": seed,
        "size": size,
        "batch_size": fixture["x"].shape[0],
        "precision": profile.precision,
        "tolerances": profile.tolerances,
        "fixture_sha256": fingerprint(fixture),
        "reference": run_id(reference) if reference else None,
        "reference_torch": torch.__version__,
        "tt_mode": profile.tt_mode,
        "status": "running",
        "backward": profile.backward,
        "fp32_acc": profile.optimizations.get("fp32_acc", False),
        "optimizations": profile.optimizations,
        "noc": profile.noc,
    }
    if (ROOT / "revisions.lock").exists():
        shutil.copyfile(ROOT / "revisions.lock", run / "inputs/revisions.lock")
    source = Path(inspect.getfile(MODELS[experiment]))
    shutil.copyfile(source, run / "inputs" / source.name)
    cfg["model_source"] = source.name
    cfg["model_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    if backend == "ttsim":
        if profile.profiler_program_support_count:
            cfg["profiler_program_support_count"] = profile.profiler_program_support_count
        elif profile.noc and experiment in ("resnet18", "alexnet"):
            # The default 1000-program buffer drops NoC markers in the later blocks.
            cfg["profiler_program_support_count"] = int(
                os.environ.get("TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT", "8000")
            )
        library = Path(os.environ.get("TT_METAL_SIMULATOR", SIMULATOR / "libttsim.so"))
        if library.is_file():
            cfg["simulator_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
        descriptor = library.parent / "soc_descriptor.yaml"
        if descriptor.is_file():
            shutil.copyfile(descriptor, run / "inputs/soc_descriptor.yaml")
        prepare_runtime(run, cfg, profile.tt_python)
        if tool("capture"):
            version = subprocess.run(
                [tool("capture"), "--help"], check=False, capture_output=True, text=True
            ).stdout.partition("\n")[0]
            cfg["tracy_capture"] = version
    if "profiler_program_support_count" in cfg:
        cfg["profile"]["profiler_program_support_count"] = cfg["profiler_program_support_count"]
    save(run / "inputs/profile.json", cfg["profile"])
    save(run / "manifest.json", cfg)
    return run


def tool(name):
    for folder in (
        METAL / "build/tools/profiler/bin",
        TOOLCHAINS / "tracy",
    ):
        path = folder / f"tracy-{name}"
        if path.is_file():
            return path
    return shutil.which(f"tracy-{name}")


def simulator_env(env, run, python):
    library = Path(env.get("TT_METAL_SIMULATOR", SIMULATOR / "libttsim.so"))
    library = library.resolve()
    if not library.is_file() or not (library.parent / "soc_descriptor.yaml").is_file():
        raise ValueError(
            "Missing Blackhole library or descriptor. Run python3 scripts/build_ttsim.py"
        )
    if not Path(python).is_file():
        raise ValueError(f"No TT interpreter at {python}")
    libdir = subprocess.check_output(
        [python, "-c", "import sys;print(sys.base_prefix + '/lib')"], text=True
    ).strip()
    env.update(
        PJRT_DEVICE="TT",
        ARCH_NAME="blackhole",
        XLA_HLO_DEBUG="1",
        # PJRT uses a fixed descriptor filename in the process temp directory.
        TMPDIR=str(run / "logs"),
        TT_METAL_SIMULATOR=str(library),
        TT_METAL_SIMULATOR_HOME=str(library.parent),
        TT_METAL_SLOW_DISPATCH_MODE="1",
        TT_METAL_DISABLE_SFPLOADMACRO="1",
        TTNN_OP_PROFILER="1",
        TT_METAL_PROFILER_NO_CACHE_OP_INFO="1",
        TT_METAL_PROFILER_DIR=str(run / "traces/metal"),
        TTMLIR_RUNTIME_LOGGER_LEVEL="DEBUG",
        TTMLIR_RUNTIME_LOGGER_FILE=str(run / "logs/runtime.log"),
        LD_LIBRARY_PATH=os.pathsep.join(filter(None, [libdir, env.get("LD_LIBRARY_PATH")])),
    )


def wait_worker(proc, run, timeout, notify, cancelled, *, steps, training):
    deadline = time.monotonic() + timeout
    phases = 2 if training else 1
    total = steps * phases
    with (run / "logs/worker.log").open(errors="replace") as progress:
        while True:
            if cancelled():
                raise KeyboardInterrupt
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, timeout)
            try:
                proc.wait(timeout=min(remaining, 0.25))
            except subprocess.TimeoutExpired:
                pass
            for line in progress:
                if match := re.fullmatch(r"step=(\d+) phase=(forward|backward)\n", line):
                    step, phase = int(match[1]), match[2]
                    # A new phase starts only after the previous sync and tensor save.
                    notify(
                        "progress",
                        message=line.strip(),
                        step=step,
                        steps=steps,
                        phase=phase,
                        completed=step * phases + int(phase == "backward"),
                        total=total,
                    )
                elif line.startswith("LLVM ERROR:"):
                    # LLVM has aborted compilation. Native teardown can hang with
                    # an open simulator, so let execute clean up the worker group.
                    raise RuntimeError(line.strip())
            if proc.returncode is not None:
                if proc.returncode == 0:
                    notify("progress", message="Finalizing traces", completed=total, total=total)
                return proc.returncode


_port_lock = Lock()
_ports = set()


@contextmanager
def tracy_port():
    with _port_lock:
        while True:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = str(sock.getsockname()[1])
            if port not in _ports:
                _ports.add(port)
                break
    try:
        yield port
    finally:
        with _port_lock:
            _ports.remove(port)


def execute(run, timeout, tt_python, notify, cancelled):
    cfg = load(run / "manifest.json")
    env = os.environ.copy()
    # The wheel worker runs in its own venv. Expose just the workspace sources
    # so it keeps its own torch, torch-xla and native runtime libraries.
    sources = [ROOT / "projects/profiler/src", ROOT / "experiments/src"]
    sources.extend((ROOT / "packages").glob("*/src"))
    env["PYTHONPATH"] = os.pathsep.join(
        [str(p) for p in sources if p.is_dir()]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    python = sys.executable
    provenance = cfg.get("provenance", {})
    local = provenance.get("runtime") == "source"
    if cfg["backend"] == "ttsim":
        cache = TOOLCHAINS.parent / "cache/profiles" / provenance["build_id"]
        env["TT_METAL_CACHE"] = str(cache / str(provenance.get("slot", 0)))
        env["OMP_NUM_THREADS"] = "1"
    capture = None
    trace = run / "traces/metal.tracy"
    with (
        tracy_port() as port,
        runtime_root(run, cfg, env),
        (run / "logs/worker.log").open("w") as log,
        (run / "logs/tracy.log").open("w") as tlog,
    ):
        if cfg["backend"] == "ttsim":
            if tt_python and not local:
                python = str(tt_python.absolute())
            simulator_env(env, run, python)
            if cfg.get("optimizations"):
                missing = cfg["optimizations"].keys() - supported(None if local else python)
                if missing:
                    raise ValueError(f"Unsupported compiler options: {', '.join(sorted(missing))}")
            env["TT_METAL_LOGGER_LEVEL"] = "INFO"
            if cfg.get("noc"):
                folder = run / "traces/noc"
                folder.mkdir(exist_ok=True)
                if "profiler_program_support_count" in cfg:
                    env["TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT"] = str(
                        cfg["profiler_program_support_count"]
                    )
                # Flush on TT-MLIR's normal profiler reads. Waiting for teardown
                # alone can lose the entire recording on TT-Sim.
                env.update(
                    TT_METAL_DEVICE_PROFILER="1",
                    TT_METAL_PROFILER_MID_RUN_DUMP="1",
                    TT_METAL_DEVICE_PROFILER_NOC_EVENTS="1",
                    TT_METAL_DEVICE_PROFILER_NOC_EVENTS_RPT_PATH=str(folder),
                    TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY="1",
                )
            if not tool("capture") or not tool("csvexport"):
                raise ValueError("Tracy tools missing. Run tt-profile build tracy")
            if not cfg["tracy_capture"].startswith("tracy-capture 0.13.3 "):
                raise ValueError(f"Unsupported Tracy version: {cfg['tracy_capture']}")
            env["TRACY_PORT"] = port
            env["TT_METAL_MEM_PROFILER"] = "1"
            capture = subprocess.Popen(
                [tool("capture"), "-a", "127.0.0.1", "-p", port, "-o", trace],
                stdout=tlog,
                stderr=subprocess.STDOUT,
            )
        try:
            with subprocess.Popen(
                (
                    ["bash", STACK_SCRIPT, "worker", run]
                    if local
                    else [python, "-u", "-m", "profiler.worker"]
                ),
                cwd=run,
                env=env,
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            ) as proc:
                try:
                    code = wait_worker(
                        proc,
                        run,
                        timeout,
                        notify,
                        cancelled,
                        steps=cfg["steps"],
                        training=cfg["backward"] != "none",
                    )
                except BaseException:
                    if proc.returncode is None:
                        try:
                            if local and (cid := run / "logs/container.id").is_file():
                                subprocess.run(
                                    ["podman", "kill", "--cidfile", cid],
                                    check=False,
                                    stdout=log,
                                    stderr=subprocess.STDOUT,
                                    timeout=15,
                                )
                        finally:
                            if proc.poll() is None:
                                os.killpg(proc.pid, signal.SIGKILL)
                    raise
        finally:
            if capture:
                if cancelled() and capture.poll() is None:
                    capture.kill()
                try:
                    capture.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    capture.kill()
                    capture.wait()
                if capture.returncode == 0 and trace.is_file() and not cancelled():
                    notify("progress", message="Processing Tracy records")
                    with (run / "traces/messages.csv").open("w") as stream:
                        subprocess.run(
                            [tool("csvexport"), "-m", "-s", ";", trace],
                            stdout=stream,
                            stderr=tlog,
                            check=True,
                            timeout=90,
                        )
                    # Keep the message export usable with older Tracy builds.
                    reader = tool("memory")
                    if reader:
                        path = run / "traces/allocations.csv"
                        with path.open("w") as stream:
                            result = subprocess.run(
                                [reader, trace], stdout=stream, stderr=tlog, check=False, timeout=90
                            )
                        if result.returncode:
                            path.unlink()
                            print("Tracy memory export failed", file=tlog)
        if code:
            raise RuntimeError(f"Worker exited {code}; see {run / 'logs/worker.log'}")
