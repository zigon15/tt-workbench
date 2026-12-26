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
    choices: tuple = (True, False)


OPTIONS = {
    "fx_fusion": Option(
        "PyTorch FX",
        "tt_enable_torch_fx_fusion_pass",
        "FX fusion",
        "Combine matching operations before AOTAutograd. Fusion can hide individual source nodes.",
    ),
    "composite_ops": Option(
        "PyTorch FX",
        "tt_enable_composite_ops",
        "Composite operations",
        "Preserve supported patterns as composite operations for downstream lowering.",
    ),
    "optimization_level": Option(
        "TT-MLIR",
        "optimization_level",
        "Optimization level",
        "0: baseline. 1: optimizer and convolution fusion. 2: also optimize memory layouts.",
        (0, 1, 2),
    ),
    "const_eval": Option(
        "TT-MLIR",
        "enable_const_eval",
        "Constant evaluation",
        "Precompute constant subgraphs. Cached weights can increase device memory use.",
    ),
    "const_eval_cpu": Option(
        "TT-MLIR",
        "enable_const_eval_on_cpu",
        "Evaluate constants on CPU",
        "Move constant evaluation to the host for higher precision.",
    ),
    "permute_matmul_fusion": Option(
        "TT-MLIR",
        "experimental_enable_permute_matmul_fusion",
        "Transpose + matmul fusion",
        "Experimental. Fuse transposes into matmul or linear operations.",
    ),
    "dram_saving": Option(
        "TT-MLIR",
        "experimental-enable-dram-space-saving-optimization",
        "DRAM space saving",
        "Experimental. Enable the TT-NN memory management pass.",
    ),
    "math_fidelity": Option(
        "TT-NN",
        "math_fidelity",
        "Math fidelity",
        "Lower fidelity can trade accuracy for speed. ttnn_default lets each operation choose.",
        ("lofi", "hifi2", "hifi3", "hifi4", "ttnn_default"),
    ),
    "fp32_acc": Option(
        "TT-NN",
        "fp32_dest_acc_en",
        "FP32 accumulation",
        "Use FP32 destination registers. Matrix inputs may still use reduced precision.",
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
