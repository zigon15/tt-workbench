"""TT-XLA compiler hooks and PJRT metrics for a single worker."""

import importlib
import importlib.util
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from tt_trace.artifacts import load, save

from ..graphs import pointwise_backward
from ..optimizations import compiler_options, worker_environment
from ..provenance import digest
from .runtime import Runtime


@contextmanager
def session(run, cfg, graphs):
    provenance = cfg.get("provenance", {})
    if provenance.get("build_id"):
        spec = importlib.util.find_spec("pjrt_plugin_tt")
        plugin = Path(spec.origin).parent / "pjrt_plugin_tt.so"
        checksum = digest(plugin)
        versions = run / "logs/versions.json"
        save(versions, {**load(versions), "plugin_sha256": checksum})
        if checksum != provenance["plugin_sha256"]:
            raise ValueError("Worker plugin differs from verified build")

    stats = {"jit_forced": "TT_METAL_FORCE_JIT_COMPILE" in os.environ}
    save(run / "logs/compilation.json", stats)
    # Configure the op model and runtime together before loading either library.
    environment = worker_environment(cfg.get("optimizations", {}))
    for key, value in environment.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

    import torch_xla
    import torch_xla.runtime as xr
    from torch_xla.debug import metrics

    xr.set_device_type("TT")
    device = torch_xla.device()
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
            "environment": {k: v for k, v in environment.items() if v is not None},
        },
    )
    torch_xla.set_custom_compile_options(
        {**pjrt, "export_path": str(run / "graphs"), "export_model_name": cfg["experiment"]}
    )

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
            yield Runtime(device, lambda: torch_xla.sync(wait=True), compile_fx)
        finally:
            save(run / "traces/fallbacks.json", metrics.executed_fallback_ops())
            (run / "logs/xla-metrics.txt").write_text(metrics.metrics_report())
            for metric in ("Compile", "Execute"):
                if data := metrics.metric_data(metric + "Time"):
                    stats[f"xla_{metric.lower()}_s"] = data[1] / 1e9
            save(run / "logs/compilation.json", stats)
