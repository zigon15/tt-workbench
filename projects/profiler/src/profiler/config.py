"""Resolve a capture request once, independently of terminal and desktop prompts."""

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

from tt_experiments import MODELS
from tt_trace.artifacts import TOOLCHAINS, load, resolve_run

from .optimizations import OPTIONS

TOLERANCES = {
    "float32": {"atol": 1e-5, "rtol": 1e-5, "relative_l2": 1e-5},
    "bfloat16": {"atol": 0.125, "rtol": 0.05, "relative_l2": 0.04},
}
PRECISION = {"cpu": "float32", "ttsim": "bfloat16"}
DEFAULTS = {"seed": 7, "steps": 2, "timeout": 600, "tt_mode": "metadata"}


def tt_interpreter(override):
    if override:
        return Path(override).absolute()
    if importlib.util.find_spec("pjrt_plugin_tt"):
        return Path(sys.executable)
    return TOOLCHAINS / "tt-venv/bin/python"


@dataclass(frozen=True)
class Profile:
    experiment: str
    backend: str
    steps: int
    seed: int
    size: int
    precision: str
    backward: str
    tolerances: dict
    reference: Path | None
    timeout: int
    tt_python: Path | None
    tt_mode: str | None
    optimizations: dict
    profiler_program_support_count: int | None
    noc: bool


def resolve(output, options):
    request = {k: v for k, v in options.items() if v is not None}
    values = {**DEFAULTS, **request}
    backend = values.get("backend", "cpu")
    reference = None
    if "reference" in values:
        if "seed" in request or "size" in request:
            raise ValueError("--reference already supplies --size and --seed")
        reference = resolve_run(output, values["reference"])
        meta = load(reference / "manifest.json")
        values.setdefault("experiment", meta["experiment"])
        values.update(seed=meta["seed"], size=meta["size"])
        if meta.get("backward") == "none":
            values.setdefault("backward", "none")
    experiment = values.get("experiment", next(iter(MODELS)))
    model = MODELS[experiment]
    precision = values.get("precision", PRECISION[backend])
    tt = backend == "ttsim"
    overrides = {k: request[k] for k in OPTIONS if k in request}
    count = values.get("profiler_program_support_count")
    if not tt and ({"tt_python", "tt_mode"} & request.keys() or values.get("noc") or overrides):
        raise ValueError("TT-specific options require --backend ttsim")
    if count is not None and not values.get("noc"):
        raise ValueError("--profiler-program-support-count requires --noc")
    if overrides.get("const_eval") is False and "const_eval_cpu" in overrides:
        raise ValueError("CPU constant evaluation requires constant evaluation")
    return Profile(
        experiment=experiment,
        backend=backend,
        steps=values["steps"],
        seed=values["seed"],
        size=values.get("size", model.sizes[0]),
        precision=precision,
        backward=values.get("backward", "none" if model.forward_only else "native"),
        tolerances={k: values.get(k, v) for k, v in TOLERANCES[precision].items()},
        reference=reference,
        timeout=values["timeout"],
        tt_python=tt_interpreter(values.get("tt_python")) if tt else None,
        tt_mode=values["tt_mode"] if tt else None,
        optimizations=overrides,
        profiler_program_support_count=count,
        noc=values.get("noc", False),
    )
