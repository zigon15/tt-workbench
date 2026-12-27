"""Run one experiment in an isolated process. A fatal PJRT error must leave a report."""

import ctypes
import faulthandler
import hashlib
import importlib
import importlib.metadata as packages
import importlib.util
import os
import platform
import resource
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from tt_experiments import make_model
from tt_trace.artifacts import append, load, save

from .activity import worker_memory
from .graphs import Graphs, pointwise_backward
from .optimizations import compiler_options, worker_environment
from .tensors import read_tensors


def versions():
    info = {"python": platform.python_version(), "torch": torch.__version__}
    for package in ("torch-xla", "pjrt-plugin-tt", "tt-lang"):
        try:
            info[package] = packages.version(package)
        except packages.PackageNotFoundError:
            continue
    if "pjrt-plugin-tt" in info:
        info["plugin_build"] = packages.metadata("pjrt-plugin-tt")["Summary"]
    return info


def tracy_marker():
    """Use the same libtracy instance as PJRT (TracyCMessage, Tracy 0.13.3)."""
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


def capture_steps(run, cfg, graphs, device, backend, sync, emit):
    fixture = read_tensors(run / "inputs/fixture.pt")
    model = make_model(cfg["experiment"], cfg["size"])
    model.load_state_dict({k: fixture[k] for k in model.state_dict()})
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
    compiled = torch.compile(forward, backend=backend, fullgraph=True, dynamic=False)
    if cfg["backend"] == "ttsim":
        # Install after loading the native libraries. Report fatal signals to
        # the coordinator even if Tracy stalls handling the re-raised signal.
        faulthandler.enable()
    sync()
    for step in range(cfg["total_steps"]):
        graphs.step = step
        if training:
            model.zero_grad(set_to_none=True)
            x.grad = None
        for phase in phases:
            print(f"step={step} phase={phase}", flush=True)
            if emit:
                emit(f"TTP_STEP:{step}:{phase}")
            start = time.perf_counter_ns()
            with (
                torch.set_grad_enabled(training),
                torch.profiler.record_function(f"step{step}/{phase}"),
            ):
                if phase == "forward":
                    y = compiled(x)
                else:
                    y.backward(dy)
                sync()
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
            if phase == "forward":
                results = {"y": y}
            else:
                results = {"x.grad": x.grad}
                results.update({f"{name}.grad": p.grad for name, p in model.named_parameters()})
            if graphs.probes:
                results.update(graphs.probes.collect())
            # Save forward data before attempting backward, including on unsupported targets.
            torch.save(
                {k: v.detach().cpu().clone() for k, v in results.items() if v is not None},
                run / f"tensors/{step}_{phase}.pt",
            )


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


def simulate(run, cfg, graphs):
    stats = {"jit_forced": "TT_METAL_FORCE_JIT_COMPILE" in os.environ}
    save(run / "logs/compilation.json", stats)
    # One isolated process per profile. The patched TT-MLIR op model and
    # runtime must make the same choice, including during weight preparation.
    for key, value in worker_environment(cfg.get("optimizations", {})).items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

    import torch_xla
    import torch_xla.runtime as xr
    from torch_xla.debug import metrics

    xr.set_device_type("TT")
    device = torch_xla.device()
    verify_libraries(run, cfg.get("provenance", {}))
    if xr.device_type() != "TT" or device.type != "xla":
        raise RuntimeError(f"Unexpected device: {device} / {xr.device_type()}")
    backend = importlib.import_module("tt_torch.backend.backend")
    tagged = cfg["tt_mode"] == "metadata"
    fx, pjrt = compiler_options(cfg.get("optimizations", {}), run)
    fx = {"tt_legacy_compile": tagged, **fx}
    save(
        run / "traces/compiler_options.json",
        {
            "FX": fx,
            "PJRT": pjrt,
            "environment": {
                k: v
                for k, v in worker_environment(cfg.get("optimizations", {})).items()
                if v is not None
            },
        },
    )
    options = {
        **pjrt,
        "export_path": str(run / "graphs"),
        "export_model_name": cfg["experiment"],
    }
    torch_xla.set_custom_compile_options(options)

    def compile_fx(gm, inputs):
        graphs.capture(gm, "fx")
        return backend.tt_backend(gm, inputs, options=fx.copy())

    compiler = graphs.tt_compiler(backend.fw_compiler, tagged)
    decompose = nullcontext()
    if graphs.pointwise:
        table = dict(backend.populate_decompositions())
        table[torch.ops.aten.convolution_backward.default] = pointwise_backward
        decompose = patch.object(backend, "populate_decompositions", return_value=table)
    with patch.object(backend, "fw_compiler", compiler), decompose:
        try:
            capture_steps(
                run,
                cfg,
                graphs,
                device,
                compile_fx,
                lambda: torch_xla.sync(wait=True),
                tracy_marker(),
            )
        finally:
            save(run / "traces/fallbacks.json", metrics.executed_fallback_ops())
            (run / "logs/xla-metrics.txt").write_text(metrics.metrics_report())
            # The text report rounds each component separately. Keep raw XLA nanoseconds.
            for metric in ("Compile", "Execute"):
                if data := metrics.metric_data(metric + "Time"):
                    stats[f"xla_{metric.lower()}_s"] = data[1] / 1e9
            save(run / "logs/compilation.json", stats)


def main(cfg=None):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    run = Path.cwd()
    if cfg is None:
        cfg = load(run / "manifest.json")
    if cfg.get("jit_diagnostics"):
        os.environ.update(TT_METAL_LOGGER_LEVEL="TRACE", TT_LOGGER_LEVEL="TRACE")
    info = versions()
    provenance = cfg.get("provenance", {})
    if cfg["backend"] == "ttsim" and provenance.get("build_id"):
        spec = importlib.util.find_spec("pjrt_plugin_tt")
        plugin = Path(spec.origin).parent / "pjrt_plugin_tt.so"
        with plugin.open("rb") as stream:
            info["plugin_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        save(run / "logs/versions.json", info)
        if info["plugin_sha256"] != provenance["plugin_sha256"]:
            raise ValueError("Worker plugin differs from verified build")
    save(run / "logs/versions.json", info)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    graphs = Graphs(run, cfg.get("backward") == "matmul", cfg.get("probe_relu"))
    cpu = cfg["backend"] == "cpu"
    profile = (
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True)
        if cpu
        else nullcontext()
    )
    with profile:
        if cpu:
            capture_steps(run, cfg, graphs, "cpu", graphs.cpu_backend, lambda: None, None)
        else:
            simulate(run, cfg, graphs)
    if cpu:
        profile.export_chrome_trace(str(run / "traces/host.json"))


if __name__ == "__main__":
    config = load(Path.cwd() / "manifest.json")
    with worker_memory(Path.cwd(), adaptive=config.get("provenance", {}).get("adaptive_workers")):
        main(config)
