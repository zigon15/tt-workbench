"""Guidance for the workload, compiler and runtime fields of a capture."""

from html import escape

from PySide6.QtGui import QTextDocumentFragment

from tt_trace.benchmarks import XLA_MODES

XLA_MODE_LABEL = "TT-XLA execution mode"
XLA_MODE_HINTS = {
    "default": "Use native compiled execution for performance measurements. "
    "Dispatches may lack PyTorch source links.",
    "metadata": "Tag dispatches with PyTorch source links for diagnostics. "
    "This can repeat backward work and increase measured cycles.",
}
XLA_MODE_HELP = "\n".join(f"{label}: {XLA_MODE_HINTS[key]}" for key, label in XLA_MODES.items())

PRECISIONS = {"float32": "FP32", "bfloat16": "BF16"}
FIDELITIES = {
    "lofi": "LoFi",
    "hifi2": "HiFi2",
    "hifi3": "HiFi3",
    "hifi4": "HiFi4",
    "ttnn_default": "TTNN auto",
}


def set_guidance(field, label, *paragraphs, reason="", status=""):
    """Keep the label's help available even when its control is disabled."""
    parts = []
    if status:
        parts.append(f"<b>{escape(label.text() + status)}</b>")
    if reason:
        parts.append(f"<b>Unavailable:</b> {escape(reason)}")
    for paragraph in paragraphs:
        if paragraph:
            for line in escape(paragraph).splitlines():
                name, separator, detail = line.partition(": ")
                parts.append(f"<b>{name}:</b> {detail}" if separator else line)
    text = "<qt>" + "<br><br>".join(parts) + "</qt>" if parts else ""
    if text != field.toolTip():
        for widget in (field, label):
            widget.setToolTip(text)
            widget.setToolTipDuration(30000)
            widget.setWhatsThis(text)
        field.setAccessibleDescription(QTextDocumentFragment.fromHtml(text).toPlainText())


def guidance(catalog, experiment, backend, precision, backward, reference):
    """Explain capture behavior that isn't apparent from the controls."""
    precision_name = PRECISIONS.get(precision, precision)
    model = catalog["models"][experiment]
    paths = "Native: " + model["training_help"]
    if backend == "ttsim" and model["training_warning"]:
        paths += " " + model["training_warning"]
    if "matmul" in model["backward_paths"]:
        paths += (
            "\nMatmul: replaces the native backward operation with two matrix multiplications "
            "for supported 1×1 convolutions. The forward pass stays unchanged. "
            "BF16 gradients can round differently."
        )
    if not reference:
        paths += "\nInference only: runs the model in evaluation mode with gradients disabled."
    elif reference.get("backward") != "none":
        paths += "\nThe selected CPU reference requires a backward pass."
    steps = "The first step can include compilation. Later steps can reuse cached programs."
    if backward != "none":
        steps += " Each step clears gradients. The profiler never updates the weights."
    noc = (
        "Minimal records operations. Benchmark adds device cycles. Full also captures "
        "NoC transfers and core participation. Compare timings with the same instrumentation."
    )
    buffer = (
        "An undersized program buffer can drop NoC records or kernel timings from later layers."
    )
    if count := model["noc_program_count"]:
        buffer += (
            f" Automatic sizing requests {count:,} programs unless the environment overrides it."
        )
    tips = {
        "variant": "Identifies one configuration of a model in suites and benchmark history. "
        "Use letters, digits, underscores or hyphens.",
        "description": "Explain the change being evaluated. Saved with this run.",
        "warmup": "Additional passes before measurement. Traces and numerical checks include them.",
        "backend": (
            "CPU: records individual PyTorch graph operations and host timings.\n"
            "TT-Sim: compiles for Blackhole and records simulated device kernels. "
            "Host time includes simulation overhead."
        ),
        "frontend": (
            "TT-XLA runs graphs through PyTorch/XLA. Experimental TT-Crank dispatches "
            "PyTorch operations directly or compiles regions on Blackhole TT-Sim."
        ),
        "stack": (
            "Reference uses the original TT-XLA pins and fixes. Aligned uses the same "
            "TT-MLIR, TT-Metal and Blackhole simulator revisions as TT-Crank."
        ),
        "execution": (
            "Eager dispatches individual PyTorch operations. Regional permits Dynamo graph "
            "breaks. Compiled requires a full graph. Unsupported Crank lowerings can still fail."
        ),
        "reference": (
            "A saved CPU run supplies its input, weights and training mode. The profiler "
            f"recomputes the expected tensors on the CPU in {precision_name} for this run."
        ),
        "steps": steps,
        "backward": paths,
        "probe_relu": (
            "Native training only. Enter * for all ReLU modules or a name pattern such as "
            "layer4.*. Adds graph outputs to check activations, masks and gradients. "
            "Diagnostic runs are excluded from rankings."
        ),
        "probe_batchnorm": (
            "Compiled TT-Crank training only. Enter * or a module pattern. "
            "Local checks use the device layer input and incoming gradient on CPU. "
            "Model checks retain the original CPU reference. Excluded from rankings."
        ),
        "precision": (
            "Input precision also applies to model weights and any supplied output gradient. "
            "BF16 has fewer significant bits than FP32 and looser default error limits."
        ),
        "noc": noc,
        "timeout": "Leave blank for unlimited execution. A positive limit covers worker startup, compilation and all steps. "
        "Trace export runs separately.",
        "profiler_program_support_count": buffer,
        "output": "Set the run directory when launching Trace Explorer with --output DIR.",
    }
    for key, description in {
        "atol": "Each element allows an error of Absolute + Relative × |reference|. "
        "The absolute term dominates near zero.",
        "rtol": "Enter a fraction (0.01 means 1%). Each element allows an error of "
        "Absolute + Relative × |reference|.",
        "relative_l2": "The tensor can fail even if every element passes individually. "
        "The limit applies to ‖result − reference‖₂ / max(‖reference‖₂, 1e-12).",
    }.items():
        if precision is None:
            tips[key] = f"{description}\nWhen blank, each run uses its precision's default."
        else:
            limit = catalog["tolerances"][precision][key]
            tips[key] = f"{description}\n{precision_name} default when blank: {limit}."
    return tips
