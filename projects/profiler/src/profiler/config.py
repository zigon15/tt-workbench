"""Resolve a capture request once, independently of terminal and desktop prompts."""

import importlib.util
import math
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from tt_experiments import BENCHMARKS, MODELS
from tt_trace.artifacts import TOOLCHAINS, load, resolve_run

from .optimizations import OPTIONS, supported

TOLERANCES = {
    "float32": {"atol": 1e-5, "rtol": 1e-5, "relative_l2": 1e-5},
    "bfloat16": {"atol": 0.125, "rtol": 0.05, "relative_l2": 0.04},
}
PRECISION = {"cpu": "float32", "ttsim": "bfloat16"}
DEFAULTS = {"seed": 7, "steps": 2, "timeout": 600, "tt_mode": "metadata"}
TT_TRAINING_TIMEOUT = {"resnet18": 3600, "alexnet": 3600}
CHOICES = {
    "experiment": list(MODELS),
    "backend": list(PRECISION),
    "precision": list(TOLERANCES),
    "backward": ["native", "matmul", "none"],
    "tt_mode": ["metadata", "default"],
    "noc": [True, False],
    **{k: option.choices for k, option in OPTIONS.items()},
}


def catalog(override=None):
    python = tt_interpreter(override)
    try:
        available = supported(python if override else None)
    except (ValueError, OSError, subprocess.SubprocessError):
        available = set()
    return {
        "version": 1,
        "benchmarks": list(BENCHMARKS),
        "models": {
            k: {
                "sizes": m.sizes,
                "vector": getattr(m, "vector", False),
                "forward_only": m.backward_paths == ("none",),
                "backward_paths": m.backward_paths,
                "tt_training_timeout": TT_TRAINING_TIMEOUT.get(k, DEFAULTS["timeout"]),
            }
            for k, m in MODELS.items()
        },
        "defaults": DEFAULTS,
        "precision": PRECISION,
        "tolerances": TOLERANCES,
        "choices": CHOICES,
        "tt_python": str(python),
        "optimizations": {
            k: {**asdict(v), "supported": k in available} for k, v in OPTIONS.items()
        },
    }


def preset(data):
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Expected a version 1 profile preset")
    options = {k: v for k, v in data.items() if k != "version"}
    for key, value in options.items():
        if key in CHOICES:
            valid = type(value) is type(CHOICES[key][0]) and value in CHOICES[key]
        elif key in (
            "size",
            "steps",
            "timeout",
            "profiler_program_support_count",
            "seed",
            "warmup",
        ):
            valid = type(value) is int and (key == "seed" or value >= (0 if key == "warmup" else 1))
        elif key in TOLERANCES["float32"]:
            valid = type(value) in (float, int) and math.isfinite(value) and value >= 0
        elif key in ("reference", "tt_python", "name", "description"):
            valid = isinstance(value, str) and value.strip() and "\0" not in value
        else:
            raise ValueError(f"Unknown preset field: {key}")
        if not valid:
            raise ValueError(f"Invalid preset value for {key}: {value!r}")
    return options


def tt_interpreter(override):
    if override:
        return Path(override).absolute()
    if importlib.util.find_spec("pjrt_plugin_tt"):
        return Path(sys.executable)
    return TOOLCHAINS / "tt-venv/bin/python"


@dataclass(frozen=True)
class Profile:
    name: str | None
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
    warmup: int = 0
    description: str | None = None

    def preset(self):
        values = asdict(self)
        values.update(values.pop("tolerances"))
        values.update(values.pop("optimizations"))
        if self.reference:
            values.pop("seed")
            values.pop("size")
            values["reference"] = str(self.reference)
        if self.tt_python:
            values["tt_python"] = str(self.tt_python)
        return {"version": 1, **{k: v for k, v in values.items() if v is not None}}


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
        if "steps" not in request:
            values["steps"] = meta.get("measured_steps", meta["steps"])
        values.update(seed=meta["seed"], size=meta["size"])
        values.setdefault("backward", "none" if meta.get("backward") == "none" else "native")
    experiment = values.get("experiment", next(iter(MODELS)))
    model = MODELS[experiment]
    if values.get("size", model.sizes[0]) not in model.sizes:
        raise ValueError(f"{experiment} supports --size {model.sizes}")
    if reference and (
        meta["backend"] != "cpu"
        or meta["experiment"] != experiment
        or meta["status"] != "completed"
    ):
        raise ValueError("Choose a completed CPU reference for the same experiment")
    backward = values.get("backward", model.backward_paths[0])
    if reference and (meta.get("backward") == "none") != (backward == "none"):
        raise ValueError("Reference and candidate must use the same training or inference mode")
    if backward not in model.backward_paths:
        raise ValueError(f"{experiment} supports backward paths: {', '.join(model.backward_paths)}")
    precision = values.get("precision", PRECISION[backend])
    tt = backend == "ttsim"
    if tt and backward != "none" and "timeout" not in request:
        values["timeout"] = TT_TRAINING_TIMEOUT.get(experiment, DEFAULTS["timeout"])
    overrides = {k: request[k] for k in OPTIONS if k in request}
    count = values.get("profiler_program_support_count")
    if not tt and ({"tt_python", "tt_mode"} & request.keys() or values.get("noc") or overrides):
        raise ValueError("TT-specific options require --backend ttsim")
    if count is not None and not values.get("noc"):
        raise ValueError("--profiler-program-support-count requires --noc")
    if overrides.get("const_eval") is False and "const_eval_cpu" in overrides:
        raise ValueError("CPU constant evaluation requires constant evaluation")
    return Profile(
        name=values.get("name"),
        experiment=experiment,
        backend=backend,
        steps=values["steps"],
        seed=values["seed"],
        size=values.get("size", model.sizes[0]),
        precision=precision,
        backward=backward,
        tolerances={k: values.get(k, v) for k, v in TOLERANCES[precision].items()},
        reference=reference,
        timeout=values["timeout"],
        tt_python=tt_interpreter(values["tt_python"]) if tt and values.get("tt_python") else None,
        tt_mode=values["tt_mode"] if tt else None,
        optimizations=overrides,
        profiler_program_support_count=count,
        noc=values.get("noc", False),
        warmup=values.get("warmup", 0),
        description=values.get("description"),
    )
