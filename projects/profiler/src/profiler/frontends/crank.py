"""Blackhole simulator worker. Load the native extension only in the Crank process."""

import os
import re
import shutil
import traceback
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tt_trace.artifacts import load, save

from ..tensors import tensor_specs
from .runtime import Runtime


def initialize():
    # The extension reads the switch in a static C++ initializer.
    if os.environ.get("TT_CRANK_USE_SIMULATOR") != "1":
        raise RuntimeError("TT-Crank requires TT_CRANK_USE_SIMULATOR=1 before import")
    from tt_crank.torch import _native

    _native.set_fallback_strict(True)
    if torch.tt.arch().lower() != "blackhole":
        raise RuntimeError("Expected the Blackhole TT-Sim device")
    _native.open_runtime_device_mesh(1, 1)
    if not any("/libttsim.so" in line for line in Path("/proc/self/maps").read_text().splitlines()):
        raise RuntimeError("TT-Crank did not load libttsim.so")
    return torch.device("tt")


def readback(outputs):
    return {key: t.detach().cpu() for key, t in outputs.items() if t is not None}


class EagerCalls(TorchDispatchMode):
    """Scope synchronous dispatch to a specific ATen call, including repeated uses."""

    def __init__(self, key, source, emit):
        super().__init__()
        self.key = key
        self.source = source
        self.emit = emit
        self.nodes = []
        self.modules = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = f"op_{len(self.nodes)}"
        node_id = f"{self.key}:{name}"
        frames = [f for f in traceback.extract_stack() if Path(f.filename).name == self.source]
        row = {
            "id": node_id,
            "op": "call_function",
            "name": name,
            "target": str(func),
            "inputs": [],
            "module": self.modules[-1] if self.modules else None,
            "source": "".join(traceback.format_list(frames)),
            "fx": None,
            "forward": None,
            "role": None,
            "result": None,
        }
        self.nodes.append(row)
        if self.emit:
            self.emit(f"TTP_ATEN:{node_id}")
        try:
            result = func(*args, **(kwargs or {}))
            row["result"] = tensor_specs(result)
            return result
        finally:
            if self.emit:
                self.emit("TTP_ATEN_END")


@contextmanager
def eager_phase(run, source, model, step, phase, emit):
    calls = EagerCalls(f"{phase}_{step}", source, emit)

    def leave(*_):
        calls.modules.pop()

    with ExitStack() as hooks:
        for name, module in model.named_modules():
            label = name or type(model).__name__
            hooks.enter_context(
                module.register_forward_pre_hook(
                    lambda _m, _x, label=label: calls.modules.append(label)
                )
            )
            hooks.enter_context(module.register_forward_hook(leave, always_call=True))
        try:
            with calls:
                yield
        finally:
            save(run / f"graphs/{calls.key}.json", {"phase": phase, "nodes": calls.nodes})


def export_graphs(run):
    """Keep Crank's index and copy available IR to Workbench's offline reader."""
    target = run / "graphs/irs"
    target.mkdir(parents=True, exist_ok=True)
    for index in (run / "graphs/crank").glob("*/artifacts.json"):
        for graph in load(index)["graphs"]:
            for dialect in ("ttir", "ttnn"):
                if file := graph[dialect]:
                    shutil.copyfile(index.parent / file, target / Path(file).name)


@contextmanager
def session(run, cfg, graphs):
    os.environ["TT_CRANK_ARTIFACTS_DIR"] = str(run / "graphs/crank")
    device = initialize()
    from tt_crank.torch import _artifacts, _compile

    mode = cfg["execution"]
    save(run / "traces/compiler_options.json", {"crank": {"optimization_level": 0}})

    def compile_fx(gm, inputs):
        graphs.capture(gm, "fx")
        return _compile.tt_backend(gm, inputs, options={_compile.CompileOption.OPT_LEVEL: 0})

    def post_aot(gm):
        phase = (
            "backward"
            if any(n.op == "placeholder" and n.name.startswith("tangents_") for n in gm.graph.nodes)
            else "forward"
        )
        graphs.capture(gm, phase)

    stats = {"synchronization": "output_readback"}
    try:
        if mode == "eager":
            observe = partial(eager_phase, run, cfg["model_source"])
            yield Runtime(device, readback, observe=observe, readback_fence=True)
        else:
            with (
                _artifacts.collect_artifacts("workbench") as collection,
                patch.object(_compile, "_post_aot_fx_hook", post_aot),
            ):
                yield Runtime(
                    device, readback, compile_fx, fullgraph=mode == "compiled", readback_fence=True
                )
                summary = collection.compile_stats()
                stats.update(
                    crank_graphs=summary.num_graphs,
                    crank_cache_hits=summary.num_cache_hits,
                    crank_compile_s=summary.total_duration_ms / 1000,
                )
    except RuntimeError as exc:
        if match := re.search(r"tt-crank strict-fallback: op `([^`]+)`", str(exc)):
            save(run / "traces/fallbacks.json", [match[1]])
        raise
    else:
        save(run / "traces/fallbacks.json", [])
    finally:
        if mode != "eager":
            # One worker per capture. Dynamo counts reasons, not the number of regions.
            reasons = torch._dynamo.utils.counters.get("graph_break", {})
            save(run / "traces/graph_breaks.json", {str(k): v for k, v in reasons.items()})
            export_graphs(run)
        save(run / "logs/compilation.json", stats)


if __name__ == "__main__":
    device = initialize()
    x = torch.ones(32, 32, dtype=torch.bfloat16).to(device)
    torch.testing.assert_close((x + x).cpu(), torch.full((32, 32), 2, dtype=torch.bfloat16))
    print("TT-Crank Blackhole addition passed")
