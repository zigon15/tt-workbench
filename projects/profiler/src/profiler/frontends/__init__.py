"""Execution choices shared by the CLI, coordinator and desktop.

Keep device imports in the worker. Both TT packages register a backend named
``tt`` and require different builds of PyTorch.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Frontend:
    label: str
    target: str
    execution: tuple[str, ...]  # First entry is the default.
    precision: tuple[str, ...] = ("float32", "bfloat16")
    experimental: bool = False
    stacks: tuple[str, ...] = ()


FRONTENDS = {
    "pytorch": Frontend("PyTorch", "cpu", ("compiled", "regional")),
    "xla": Frontend("TT-XLA", "ttsim", ("compiled",), stacks=("reference", "aligned")),
    "crank": Frontend(
        "TT-Crank",
        "ttsim",
        ("eager", "regional", "compiled"),
        ("bfloat16",),
        experimental=True,
        stacks=("aligned",),
    ),
}


def selection(target, request, precision):
    name = request.get("frontend", "pytorch" if target == "cpu" else "xla")
    spec = FRONTENDS[name]
    if target != spec.target:
        raise ValueError(f"{spec.label} requires --backend {spec.target}")
    execution = request.get("execution", spec.execution[0])
    if execution not in spec.execution:
        raise ValueError(f"{spec.label} supports --execution {', '.join(spec.execution)}")
    if precision not in spec.precision:
        raise ValueError(f"{spec.label} supports --precision {', '.join(spec.precision)}")
    return name, execution
