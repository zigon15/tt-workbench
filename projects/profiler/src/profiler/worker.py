"""Run one experiment in an isolated process. A fatal PJRT error must leave a report."""

import ctypes
import faulthandler
import hashlib
import importlib.metadata as packages
import os
import platform
import resource
import time
from functools import partial
from pathlib import Path

import torch

from tt_experiments import make_model
from tt_trace.artifacts import append, load, save

from .activity import worker_memory
from .frontends.runtime import open_frontend
from .graphs import Graphs
from .tensors import read_tensors


def versions():
    info = {"python": platform.python_version(), "torch": torch.__version__}
    for package in ("torch-xla", "pjrt-plugin-tt", "tt-lang", "tt-crank", "nanobind"):
        try:
            info[package] = packages.version(package)
        except packages.PackageNotFoundError:
            continue
    if "pjrt-plugin-tt" in info:
        info["plugin_build"] = packages.metadata("pjrt-plugin-tt")["Summary"]
    return info


def tracy_marker():
    """Use the loaded runtime's libtracy instance (TracyCMessage, Tracy 0.13.3/0.14.1)."""
    if "TRACY_PORT" not in os.environ:
        return None
    paths = {
        line.split()[-1]
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/libtracy.so" in line
    }
    if len(paths) != 1:
        print(f"No unique Tracy library: {paths}")
        return None
    lib = ctypes.CDLL(paths.pop())
    log = lib.___tracy_emit_logString
    log.argtypes = [ctypes.c_int8, ctypes.c_int32, ctypes.c_int32, ctypes.c_size_t, ctypes.c_char_p]
    log.restype = None

    def emit(message):
        data = message.encode()
        log(2, 0, 0, len(data), data)

    return emit


def image_input(model, x, run):
    """Keep the checked fixture unchanged. Measure the one-time host conversion."""
    start = time.perf_counter_ns()
    packed = x.permute(0, 2, 3, 1).contiguous()
    elapsed = time.perf_counter_ns() - start
    save(
        run / "traces/input_packing.json",
        {
            "layout": "NHWC",
            "shape": list(packed.shape),
            "host_ns": elapsed,
        },
    )

    def from_nhwc(image):
        return model(image.permute(0, 3, 1, 2))

    return from_nhwc, packed


def capture_steps(run, cfg, graphs, runtime, emit):
    device = runtime.device
    fixture = read_tensors(run / "inputs/fixture.pt")
    model = make_model(cfg["experiment"], cfg["size"])
    model.load_state_dict({k: fixture[k] for k in model.state_dict()})
    if cfg.get("probe_batchnorm"):
        from .probes import BatchNormProbes

        graphs.batchnorm = BatchNormProbes(model, cfg["probe_batchnorm"])
        save(run / "graphs/batchnorm.json", graphs.batchnorm.eps)
    dtype = getattr(torch, cfg["precision"])
    training = cfg.get("backward") != "none"
    model.to(dtype=dtype).to(device).train(training)
    x = fixture["x"].to(dtype)
    forward = model
    if cfg.get("optimizations", {}).get("nhwc_input"):
        forward, x = image_input(model, x, run)
    x = x.to(device).requires_grad_(training)
    phases = ("forward", "backward") if training else ("forward",)
    if training:
        dy = fixture["dy"].to(dtype).to(device)
    forward = runtime.prepare(forward)
    if cfg["backend"] == "ttsim":
        # Install after loading the native libraries. Report fatal signals to
        # the coordinator even if Tracy stalls handling the re-raised signal.
        faulthandler.enable()
    runtime.synchronize()
    for step in range(cfg["total_steps"]):
        graphs.step = step
        if training:
            model.zero_grad(set_to_none=True)
            x.grad = None
        for phase in phases:
            print(f"step={step} phase={phase}", flush=True)
            with runtime.phase(model, step, phase, emit):
                if emit:
                    emit(f"TTP_STEP:{step}:{phase}")
                start = time.perf_counter_ns()
                with (
                    torch.set_grad_enabled(training),
                    torch.profiler.record_function(f"step{step}/{phase}"),
                ):
                    if phase == "forward":
                        y = forward(x)
                        if cfg["experiment"] == "batchnorm_check":
                            y, observations = y
                    else:
                        y.backward(dy)
                    results = runtime.synchronize(partial(phase_results, phase, y, x, model))
                elapsed = time.perf_counter_ns() - start
                if emit:
                    emit("TTP_END")
            append(
                run / "traces/phases.jsonl",
                {
                    "step": step,
                    "phase": phase,
                    "synchronised_host_ns": elapsed,
                },
            )
            # Save forward data before attempting backward, including on unsupported targets.
            if results is None:
                results = phase_results(phase, y, x, model)
            if cfg["experiment"] == "batchnorm_check" and phase == "forward":
                results.update(model.statistics(observations))
            if graphs.probes:
                results.update(graphs.probes.collect())
            if graphs.batchnorm:
                results.update(graphs.batchnorm.collect())
            torch.save(
                {k: v.detach().cpu().clone() for k, v in results.items() if v is not None},
                run / f"tensors/{step}_{phase}.pt",
            )


def phase_results(phase, y, x, model):
    if phase == "forward":
        return {"y": y}
    return {"x.grad": x.grad, **{f"{name}.grad": p.grad for name, p in model.named_parameters()}}


def verify_libraries(run, provenance):
    # Editable TT-XLA's package description uses its upstream pins, even when
    # CMake was given a different TT-MLIR or TT-Metal checkout. Verify the
    # binaries loaded by this process against the actual build instead.
    expected = provenance.get("artifacts", {})
    if not expected:
        return
    loaded = {}
    verified = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6:
            continue
        path = Path(fields[5])
        name = path.name.partition(".so")[0] + ".so"
        if name not in expected or path in loaded:
            continue
        with path.open("rb") as stream:
            loaded[path] = hashlib.file_digest(stream, "sha256").hexdigest()
        if loaded[path] != expected[name]:
            raise ValueError(f"Unexpected library in worker: {path}")
        verified.add(name)
    save(run / "logs/libraries.json", {str(k): v for k, v in loaded.items()})
    required = {name for name in expected if name.endswith(".so")}
    missing = required - verified
    if missing:
        raise ValueError(f"Could not verify runtime libraries: {sorted(missing)}")


def main(cfg=None):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    run = Path.cwd()
    if cfg is None:
        cfg = load(run / "manifest.json")
    if cfg.get("jit_diagnostics"):
        os.environ.update(TT_METAL_LOGGER_LEVEL="TRACE", TT_LOGGER_LEVEL="TRACE")
    info = versions()
    provenance = cfg.get("provenance", {})
    save(run / "logs/versions.json", info)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    graphs = Graphs(run, cfg.get("backward") == "matmul", cfg.get("probe_relu"))
    with open_frontend(run, cfg, graphs) as runtime:
        emit = None
        if cfg["backend"] == "ttsim":
            verify_libraries(run, provenance)
            emit = tracy_marker()
            if cfg.get("frontend") == "crank" and emit is None:
                raise RuntimeError("No unique Tracy library for TT-Crank phase markers")
        capture_steps(run, cfg, graphs, runtime, emit)


if __name__ == "__main__":
    config = load(Path.cwd() / "manifest.json")
    with worker_memory(Path.cwd(), adaptive=config.get("provenance", {}).get("adaptive_workers")):
        main(config)
