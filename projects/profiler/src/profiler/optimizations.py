"""Allowlisted TT compiler controls. Omitted values leave the compiler in charge."""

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
    requires_patch: str = ""
    min_level: int = 0


OPTIONS = {
    "aot_autograd": Option(
        "PyTorch FX",
        "tt_use_aot_autograd",
        "AOTAutograd",
        "Use TT-XLA's AOTAutograd path (default on). Disable only for inference.",
        experimental=True,
    ),
    "lazy_execution": Option(
        "PyTorch FX",
        "tt_lazy_execution",
        "Lazy execution",
        "Defer legacy executor synchronisation until the profiler step boundary. Requires metadata mode.",
        experimental=True,
    ),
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
        "1: adds the optimizer and convolution weight preparation.\n"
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
    "const_eval_inputs_to_system_memory": Option(
        "TT-MLIR",
        "enable_const_eval_inputs_to_system_memory",
        "Constant inputs in system memory",
        "Move inputs of constant evaluation functions to system memory (default on).",
        experimental=True,
    ),
    "weight_dtype": Option(
        "TT-MLIR",
        "experimental_weight_dtype",
        "Matrix weight precision",
        "Convert eligible matrix and linear weights to block float for BF16 inference.",
        choices=("bfp_bf8", "bfp_bf4"),
        experimental=True,
        tradeoff="Compare separately from BF16 weights. Tile support and accuracy vary.",
    ),
    "permute_matmul_fusion": Option(
        "TT-MLIR",
        "experimental_enable_permute_matmul_fusion",
        "Transpose + matmul fusion",
        "A matrix multiplication or linear layer can read its input in transposed order, "
        "avoiding a separate transpose and temporary buffer when the layout permits.",
        experimental=True,
    ),
    "conv_multiply_fusion": Option(
        "TT-MLIR",
        "experimental_enable_fusing_conv2d_with_multiply_pattern",
        "Conv + scale / BatchNorm fusion",
        "Fold constant channel scales into convolutions. Also enables inference "
        "BatchNorm decomposition. TT-XLA defaults to Off.",
        tradeoff="Check small residuals for invalid bias fusion and compare BF16 errors.",
        experimental=True,
    ),
    "d2m_fusion": Option(
        "TT-MLIR",
        "enable_create_d2m_subgraphs",
        "D2M elementwise fusion",
        "Compile compatible elementwise subgraphs together at optimization level 1 or 2.",
        tradeoff="Generated kernels can change rounding, compile time and L1 pressure. Known grid failures on Blackhole TT-Sim.",
        experimental=True,
        min_level=1,
    ),
    "eltwise_activation_fusion": Option(
        "TT-MLIR",
        "enable_eltwise_activation_fusion",
        "Binary + activation fusion",
        "Fuse eligible unary activations into binary operations such as residual adds.",
        experimental=True,
        requires_patch="compiler-controls",
    ),
    "row_major_layouts": Option(
        "TT-MLIR",
        "enable_row_major_layouts",
        "Row-major layout search",
        "Consider row-major layouts when choosing tensor placement at level 2.",
        experimental=True,
        requires_patch="compiler-controls",
        min_level=2,
    ),
    "max_legal_layouts": Option(
        "TT-MLIR",
        "optimizer_max_legal_layouts",
        "Maximum candidate layouts",
        "Limit the number of legal sharded layouts per operation at level 2. Default: 64.",
        choices=(32, 64, 128, 256),
        experimental=True,
        requires_patch="compiler-controls",
        min_level=2,
    ),
    "l1_usage_percent": Option(
        "TT-MLIR",
        "optimizer_l1_usage_percent",
        "L1 budget (%)",
        "Cap the percentage of L1 available for tensors at level 2. Default: 95.",
        choices=(75, 80, 85, 90, 95, 98),
        experimental=True,
        requires_patch="compiler-controls",
        min_level=2,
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
    "sdpa_precision": Option(
        "TT-MLIR",
        "TT_WORKBENCH_SDPA_PRECISION",
        "Fused attention precision",
        "Override only fused SDPA. Omit to inherit math fidelity and FP32 accumulation.",
        tradeoff="Streaming attention disables FP32 destination accumulation. Rank separately.",
        choices=("hifi2-bf16", "hifi4-bf16"),
        experimental=True,
        requires_patch="sdpa-precision",
    ),
    "conv_tuning": Option(
        "TT-NN",
        "TT_WORKBENCH_CONV_TUNING",
        "Convolution buffering and reuse",
        "At level 2, test activation or weight double buffering, both buffers, full inner "
        "dimension on block shards, or activation reuse on height shards.",
        tradeoff="Larger buffers consume L1. Reuse and double buffering are mutually exclusive.",
        choices=("act-buffer", "weights-buffer", "both-buffers", "full-inner", "reuse"),
        experimental=True,
        requires_patch="compiler-controls",
        min_level=2,
    ),
    "conv_full_inner": Option(
        "Convolution search",
        "TT_WORKBENCH_FULL_INNER",
        "Full inner dimension",
        "Use the full reduction dimension on block shards, independently of double buffering.",
        experimental=True,
        requires_patch="phase4-controls",
        min_level=2,
    ),
    "conv_block_height": Option(
        "Convolution search",
        "TT_WORKBENCH_BLOCK_HEIGHT",
        "Activation block height",
        "Request a block height in elements. TT-NN can reduce it to a legal divisor.",
        choices=(32, 64, 128, 256),
        experimental=True,
        requires_patch="phase4-controls",
        min_level=2,
    ),
    "conv_width_divisor": Option(
        "Convolution search",
        "TT_WORKBENCH_WIDTH_DIVISOR",
        "Activation width divisor",
        "Divide activation block width for eligible width-sharded convolutions.",
        choices=(1, 2, 4),
        experimental=True,
        requires_patch="phase4-controls",
        min_level=2,
    ),
    "conv_split_reader": Option(
        "Convolution search",
        "TT_WORKBENCH_SPLIT_READER",
        "Split activation reader",
        "Override the reader heuristic only on height shards. Check the effective kernel.",
        experimental=True,
        requires_patch="phase4-controls",
        min_level=2,
    ),
    "conv_halo_reallocation": Option(
        "Convolution search",
        "TT_WORKBENCH_REALLOCATE_HALO",
        "Reallocate halo output",
        "Reallocate the halo buffer after releasing eligible inputs. Turning this off can save moves.",
        experimental=True,
        requires_patch="phase4-controls",
        min_level=2,
    ),
    "conv_shards": Option(
        "Convolution search",
        "TT_WORKBENCH_SHARD_POLICY",
        "Convolution shard preference",
        "Rank legal sharded L1 convolution outputs by layout or estimated tile work per core.",
        choices=("height", "width", "block", "auto-grid"),
        experimental=True,
        requires_patch="phase4-controls",
        min_level=2,
    ),
    "optimizer_beam": Option(
        "Convolution search",
        "TT_WORKBENCH_BEAM",
        "Layout search beam width",
        "Keep this many candidates per operation during propagation. Default: 8.",
        choices=(4, 8, 16, 32),
        experimental=True,
        requires_patch="phase4-controls",
        min_level=2,
    ),
    "nhwc_input": Option(
        "Input preparation",
        "nhwc_input",
        "Pack images as NHWC",
        "Pack inference images on the CPU before upload, restoring the model's logical NCHW "
        "order inside the graph. Packing time is reported separately from device span.",
        experimental=True,
    ),
    "optimizer_decision_trace": Option(
        "Compiler diagnostics",
        "optimizer_decision_trace",
        "Optimizer decision trace",
        "Save per-graph layout and spill decisions under reports/compiler/decisions.",
        experimental=True,
        requires_patch="compiler-controls",
        min_level=1,
    ),
    "compiler_perf_metrics": Option(
        "Compiler diagnostics",
        "ttnn_perf_metrics_enabled",
        "Compiler performance estimates",
        "Save estimated compute and DRAM costs under reports/compiler. "
        "Use measured cycles for comparisons.",
        experimental=True,
    ),
}

MAXIMUM_PERFORMANCE = {
    "optimization_level": 2,
    "math_fidelity": "hifi4",
    "fp32_acc": True,
    "fx_fusion": True,
    "composite_ops": True,
    "const_eval": True,
    "const_eval_cpu": True,
    "permute_matmul_fusion": True,
    "conv_multiply_fusion": True,
    "d2m_fusion": True,
}


def worker_environment(overrides):
    """Each TT worker gets only its own explicit overrides, before importing torch_xla."""
    return {
        option.key: str(overrides[name]).lower() if name in overrides else None
        for name, option in OPTIONS.items()
        if option.key.startswith("TT_WORKBENCH_")
    }


def compiler_options(overrides, run=None):
    fx, pjrt = {}, {}
    for name, value in overrides.items():
        option = OPTIONS[name]
        if option.stage == "PyTorch FX":
            fx[option.key] = value
        elif option.key.startswith("TT_WORKBENCH_") or name == "nhwc_input":
            continue
        else:
            pjrt[option.key] = str(value).lower()
    if run is not None and overrides.get("compiler_perf_metrics"):
        folder = run / "reports/compiler"
        folder.mkdir(parents=True, exist_ok=True)
        pjrt["ttnn_perf_metrics_output_file"] = str(folder / "estimates.json")
    return fx, pjrt


def supported(backend_path, plugin_path):
    """Check the selected installation without loading PJRT or initializing a device.

    The plugin has no option enumeration API. Check for literal option keys in
    the parser binary and backend source; execution still validates the graph.
    """
    fx = backend_path.read_bytes()
    plugin = plugin_path.read_bytes()
    return {"nhwc_input"} | {
        name
        for name, option in OPTIONS.items()
        if not option.key.startswith("TT_WORKBENCH_")
        and option.key.encode() in (fx if option.stage == "PyTorch FX" else plugin)
    }
