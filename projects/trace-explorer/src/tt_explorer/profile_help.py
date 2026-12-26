"""Guidance for the workload, compiler and runtime fields of a capture."""

from html import escape

from PySide6.QtGui import QTextDocumentFragment

PRECISIONS = {"float32": "FP32", "bfloat16": "BF16"}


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
    paths = "Native: one convolution backward operation computes both input and weight gradients."
    if experiment == "resnet18":
        paths = (
            "Native: trains with two images per batch so BatchNorm can use 1×1 feature maps. "
            "Records input and parameter gradients."
        )
    elif experiment in ("tiny_cnn", "single_conv"):
        if backend == "ttsim":
            paths += " On TT-Sim the 1×1 kernel can exceed its circular buffer limit."
        paths += (
            "\nMatmul: replaces the native backward operation with two matrix multiplications "
            "for supported 1×1 convolutions. The forward pass stays unchanged. "
            "BF16 gradients can round differently."
        )
    else:
        paths = "Native: record input and parameter gradients through the original model."
    if not reference:
        paths += "\nInference only: runs the model in evaluation mode with gradients disabled."
    elif reference.get("backward") != "none":
        paths += "\nThe selected CPU reference requires a backward pass."
    steps = "The first step can include compilation. Later steps reuse the compiled graph."
    if backward != "none":
        steps += " Each step clears gradients. The profiler never updates the weights."
    noc = "Core activity and per-link traffic require device instrumentation, which adds overhead."
    buffer = "An undersized program buffer can drop NoC records from later layers."
    if experiment == "resnet18":
        buffer += " Automatic sizing requests 8,000 programs unless the environment overrides it."
    tips = {
        "description": "Explain the change being evaluated. Saved with this run.",
        "warmup": "Additional passes before measurement. Traces and numerical checks include them.",
        "backend": (
            "CPU: records individual PyTorch graph operations and host timings.\n"
            "TT-Sim: compiles for Blackhole and records simulated device kernels. "
            "Host time includes simulation overhead."
        ),
        "reference": (
            "A saved CPU run supplies its input, weights and training mode. The profiler "
            "recomputes the expected tensors in eager FP32 even when you reuse a run."
        ),
        "steps": steps,
        "backward": paths,
        "precision": (
            "Input precision also applies to model weights and any supplied output gradient. "
            "BF16 has fewer significant bits than FP32 and looser default error limits."
        ),
        "noc": noc,
        "timeout": "One time limit covers worker startup, compilation and all steps. "
        "Trace export runs separately.",
        "tt_python": "Leave blank to build and run the local TT stack. An explicitly selected "
        "wheel must match the source and supply build evidence. Otherwise the profiler builds from source.",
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
        limit = catalog["tolerances"][precision][key]
        tips[key] = f"{description}\n{precision_name} default when blank: {limit}."
    return tips
