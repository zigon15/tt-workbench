"""Allowlisted TT compiler controls. Omitted values leave the compiler in charge."""

import json
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class Option:
    stage: str
    key: str
    label: str
    help: str
    recommendation: str = ""
    tradeoff: str = ""
    measure: str = ""
    choices: tuple = (True, False)
    experimental: bool = False
    inference_recommendation: str = ""


OPTIONS = {
    "fx_fusion": Option(
        "PyTorch FX",
        "tt_enable_torch_fx_fusion_pass",
        "FX fusion",
        "Combines matching PyTorch operations before autograd builds the backward graph. "
        "Fused operations can lose their individual source links.",
        recommendation="Turn this off to inspect the original FX nodes before later compiler passes.",
    ),
    "composite_ops": Option(
        "PyTorch FX",
        "tt_enable_composite_ops",
        "Composite operations",
        "After FX fusion, the compiler can preserve a recognized pattern as one operation "
        "through later stages.",
        tradeoff="This can enable a specialized kernel but limit rewrites inside the group.",
    ),
    "optimization_level": Option(
        "TT-MLIR",
        "optimization_level",
        "Optimization level",
        "0: baseline TT-MLIR pipeline.\n"
        "1: adds the optimizer and convolution fusion.\n"
        "2: also optimizes tensor layouts in memory.",
        tradeoff="Level 0 still allows earlier PyTorch FX fusion.",
        choices=(0, 1, 2),
    ),
    "const_eval": Option(
        "TT-MLIR",
        "enable_const_eval",
        "Constant evaluation",
        "Evaluates constant subgraphs during compilation. The device can reuse the results "
        "on each step, at the cost of storing them in memory.",
        inference_recommendation=(
            "For inference with fixed weights, this can move weight transformations out of the "
            "forward pass."
        ),
    ),
    "const_eval_cpu": Option(
        "TT-MLIR",
        "enable_const_eval_on_cpu",
        "Evaluate constants on CPU",
        "The CPU evaluates constant subgraphs during compilation. "
        "The compiled model still targets TT-Sim.",
        tradeoff="Higher precision during precomputation can change rounding and add compile time.",
    ),
    "permute_matmul_fusion": Option(
        "TT-MLIR",
        "experimental_enable_permute_matmul_fusion",
        "Transpose + matmul fusion",
        "A matrix multiplication or linear layer can read its input in transposed order, "
        "avoiding a separate transpose and temporary buffer when the layout permits.",
        experimental=True,
    ),
    "dram_saving": Option(
        "TT-MLIR",
        "experimental-enable-dram-space-saving-optimization",
        "DRAM space saving",
        "The TT-NN memory management pass can lower peak DRAM use at the cost of extra "
        "data movement.",
        measure="Peak live memory counts overlapping allocations, unlike total bytes transferred.",
        experimental=True,
    ),
    "math_fidelity": Option(
        "TT-NN",
        "math_fidelity",
        "Math fidelity",
        "lofi, hifi2, hifi3 and hifi4 request increasing arithmetic fidelity. "
        "ttnn_default lets each operation choose.",
        tradeoff="Lower fidelity can save cycles by reducing multiplication precision. "
        "FP32 accumulation cannot recover bits already lost in a product.",
        choices=("lofi", "hifi2", "hifi3", "hifi4", "ttnn_default"),
    ),
    "fp32_acc": Option(
        "TT-NN",
        "fp32_dest_acc_en",
        "FP32 accumulation",
        "32-bit destination registers reduce rounding in long sums. "
        "Matrix inputs can still use reduced precision.",
        tradeoff="Fewer output tiles fit in the destination registers at once.",
    ),
}


def compiler_options(overrides):
    fx, pjrt = {}, {}
    for name, value in overrides.items():
        option = OPTIONS[name]
        if option.stage == "PyTorch FX":
            fx[option.key] = value
        else:
            pjrt[option.key] = str(value).lower()
    return fx, pjrt


def supported(python):
    """Check the selected installation without loading PJRT or initializing a device.

    The plugin has no option enumeration API. Check for literal option keys in
    the parser binary and backend source; execution still validates the graph.
    """
    if python is None:
        from .provenance import PLUGIN, UPSTREAM

        if not PLUGIN.exists():
            return set(OPTIONS)  # The first build will check these before launch.
        fx = (UPSTREAM / "tt-xla/python_package/tt_torch/backend/backend.py").read_bytes()
        plugin = PLUGIN.read_bytes()
        return {
            name
            for name, option in OPTIONS.items()
            if option.key.encode() in (fx if option.stage == "PyTorch FX" else plugin)
        }
    script = """
import importlib.util, json, pathlib, sys
def read(package, filename):
    spec = importlib.util.find_spec(package)
    if spec and spec.submodule_search_locations:
        path = pathlib.Path(next(iter(spec.submodule_search_locations))) / filename
        if path.is_file():
            return path.read_bytes()
    return b''
fx = read('tt_torch', 'backend/backend.py')
plugin = read('pjrt_plugin_tt', 'pjrt_plugin_tt.so')
print(json.dumps([name for name, (key, frontend) in json.loads(sys.argv[1]).items()
                  if key.encode() in (fx if frontend else plugin)]))
"""
    keys = {k: (v.key, v.stage == "PyTorch FX") for k, v in OPTIONS.items()}
    result = subprocess.run(
        [python, "-c", script, json.dumps(keys)],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    return set(json.loads(result.stdout))
