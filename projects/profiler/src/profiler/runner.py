"""Manage isolated execution, cancellation and Tracy collection."""

import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from threading import Lock

from tt_experiments import MODELS
from tt_trace.artifacts import OUTPUT, SIMULATOR, WORKSPACE, save
from tt_trace.worker_log import fatal_worker_error

from .build import TracyTools, stack_command, stack_root
from .events import Progress
from .kernel_cache import cache_path, use_cache
from .op_model import prepare_runtime, runtime_root
from .provenance import digest


def prepare(run, cfg, tracy: TracyTools | None):
    crank = cfg.get("frontend") == "crank"
    stack = "aligned" if crank else cfg.get("stack")
    lock = WORKSPACE / ("revisions.aligned.lock" if stack == "aligned" else "revisions.lock")
    if lock.exists():
        shutil.copyfile(lock, run / "inputs/revisions.lock")
    source = MODELS[cfg["experiment"]].source
    copied = run / "inputs" / source.name
    shutil.copyfile(source, copied)
    cfg["model_source"] = source.name
    cfg["model_sha256"] = digest(copied)
    if tracy:
        cfg["tracy_capture"] = tracy.version
        cfg["simulator_sha256"] = cfg["provenance"]["artifacts"]["libttsim.so"]
        root = stack_root(cfg["provenance"])
        simulator = SIMULATOR if root == OUTPUT else root / "toolchains/ttsim/blackhole"
        if crank:
            from .crank_stack import SIMULATOR as crank_simulator

            simulator = (
                root / "upstream/tt-mlir/build/ttsim_home"
                if cfg["provenance"].get("performance_stack")
                else crank_simulator
            )
        shutil.copyfile(simulator / "soc_descriptor.yaml", run / "inputs/soc_descriptor.yaml")
        prepare_runtime(run, cfg, root / "upstream/tt-metal")
        if crank and cfg["optimizations"].get("optimization_level") and "op_model" not in cfg:
            raise ValueError("Optimized TT-Crank requires the verified Blackhole P150 mock grid")
        if crank and cfg["device_timing"] and "noc_firmware" not in cfg:
            raise ValueError("TT-Crank timing requires the verified Blackhole profiler firmware")
    save(run / "manifest.json", cfg)


def simulator_env(run, cfg, port):
    provenance = cfg["provenance"]
    metal = stack_root(provenance) / "upstream/tt-metal"
    env = os.environ.copy()
    if image := provenance.get("image"):
        env["TT_WORKBENCH_IMAGE"] = image
    env.update(
        PJRT_DEVICE="TT",
        XLA_HLO_DEBUG="1",
        # PJRT uses a fixed descriptor filename in the process temp directory.
        TMPDIR=str(run / "logs"),
        OMP_NUM_THREADS="1",
        TRACY_PORT=port,
        TT_METAL_CACHE=str(cache_path(cfg, metal)),
        TT_METAL_LOGGER_LEVEL="INFO",
        TT_METAL_MEM_PROFILER="1",
        TTNN_OP_PROFILER="1",
        TT_METAL_PROFILER_NO_CACHE_OP_INFO="1",
        TT_METAL_PROFILER_DIR=str(run / "traces/metal"),
        TTMLIR_RUNTIME_LOGGER_LEVEL="DEBUG",
        TTMLIR_RUNTIME_LOGGER_FILE=str(run / "logs/runtime.log"),
    )
    # The preset owns instrumentation even when launched from a profiling shell.
    for key in (
        "TT_METAL_DEVICE_PROFILER",
        "TT_METAL_DEVICE_PROFILER_NOC_EVENTS",
        "TT_METAL_DEVICE_PROFILER_NOC_EVENTS_RPT_PATH",
        "TT_METAL_PROFILER_MID_RUN_DUMP",
        "TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY",
        "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT",
    ):
        env.pop(key, None)
    if cfg.get("device_timing", cfg["noc"]):
        if "profiler_program_support_count" in cfg:
            env["TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT"] = str(
                cfg["profiler_program_support_count"]
            )
        # Waiting for teardown alone can lose the entire recording on TT-Sim.
        env.update(
            TT_METAL_DEVICE_PROFILER="1",
            TT_METAL_PROFILER_MID_RUN_DUMP="1",
            TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY="1",
        )
    if cfg["noc"]:
        folder = run / "traces/noc"
        folder.mkdir(exist_ok=True)
        env.update(
            TT_METAL_DEVICE_PROFILER_NOC_EVENTS="1",
            TT_METAL_DEVICE_PROFILER_NOC_EVENTS_RPT_PATH=str(folder),
        )
    return env


def wait_worker(proc, run, timeout, notify, cancelled, *, steps, training):
    deadline = time.monotonic() + timeout if timeout is not None else None
    phases = 2 if training else 1
    total = steps * phases
    with (run / "logs/worker.log").open(errors="replace") as progress:
        while True:
            if cancelled():
                raise KeyboardInterrupt
            remaining = deadline - time.monotonic() if deadline is not None else 0.25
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
                        Progress(
                            message=line.strip(),
                            step=step,
                            steps=steps,
                            phase=phase,
                            completed=step * phases + int(phase == "backward"),
                            total=total,
                        )
                    )
                elif fatal := fatal_worker_error(line):
                    # Tracy can wait indefinitely for shutdown after a fatal signal.
                    raise RuntimeError(fatal)
            if proc.returncode is not None:
                if proc.returncode == 0:
                    notify(Progress("Finalizing traces", completed=total, total=total))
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


def run_worker(run, cfg, notify, cancelled, *, env=None):
    tt = cfg["backend"] == "ttsim"
    command = (
        stack_command(stack_root(cfg["provenance"]), "worker", run)
        if tt
        else [sys.executable, "-u", "-m", "profiler.worker"]
    )
    with (
        (run / "logs/worker.log").open("w") as log,
        subprocess.Popen(
            command, cwd=run, env=env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT
        ) as proc,
    ):
        try:
            code = wait_worker(
                proc,
                run,
                cfg.get("timeout"),
                notify,
                cancelled,
                steps=cfg["total_steps"],
                training=cfg["backward"] != "none",
            )
        finally:
            if proc.poll() is None:
                try:
                    cid = run / "logs/container.id"
                    if tt and cid.is_file():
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
    if code:
        raise RuntimeError(f"Worker exited {code}; see {run / 'logs/worker.log'}")


def export_tracy(trace, tools, log):
    with trace.with_name("messages.csv").open("w") as stream:
        subprocess.run(
            [tools.csvexport, "-m", "-s", ";", trace],
            stdout=stream,
            stderr=log,
            check=True,
            timeout=90,
        )
    # The message export remains usable without the optional memory reader.
    if tools.memory:
        path = trace.with_name("allocations.csv")
        with path.open("w") as stream:
            result = subprocess.run(
                [tools.memory, trace], stdout=stream, stderr=log, check=False, timeout=90
            )
        if result.returncode:
            path.unlink()
            print("Tracy memory export failed", file=log)


def execute(run, cfg, notify, cancelled, tracy: TracyTools | None):
    if tracy is None:
        run_worker(run, cfg, notify, cancelled)
        return

    trace = run / "traces/metal.tracy"
    with tracy_port() as port, (run / "logs/tracy.log").open("w") as log:
        env = simulator_env(run, cfg, port)
        metal = stack_root(cfg["provenance"]) / "upstream/tt-metal"
        with runtime_root(run, cfg, env, metal), use_cache(cfg, env):
            stats = cfg["compilation"]
            stats["runtime_root"] = env.get("TT_METAL_RUNTIME_ROOT", str(metal))
            capture = subprocess.Popen(
                [tracy.capture, "-a", "127.0.0.1", "-p", port, "-o", trace],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                launched = time.monotonic()
                run_worker(run, cfg, notify, cancelled, env=env)
            finally:
                finished = time.monotonic()
                stats["worker_s"] = finished - launched
                # A failed worker can still leave a useful partial trace.
                if cancelled() and capture.poll() is None:
                    capture.kill()
                try:
                    capture.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    capture.kill()
                    capture.wait()
                if capture.returncode == 0 and trace.is_file() and not cancelled():
                    notify(Progress("Processing Tracy records"))
                    export_tracy(trace, tracy, log)
                stats["trace_processing_s"] = time.monotonic() - finished
