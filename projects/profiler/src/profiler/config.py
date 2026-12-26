"""Resolve a capture request once, independently of terminal and desktop prompts."""

import math
import os
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

from tt_experiments import MODELS, benchmark_names
from tt_trace.artifacts import load, resolve_run, step_counts

from .optimizations import OPTIONS

TOLERANCES = {
    "float32": {"atol": 1e-5, "rtol": 1e-5, "relative_l2": 1e-5},
    "bfloat16": {"atol": 0.125, "rtol": 0.05, "relative_l2": 0.04},
}
PRECISION = {"cpu": "float32", "ttsim": "bfloat16"}
DEFAULTS = {"seed": 7, "steps": 2, "timeout": 600, "tt_mode": "metadata"}
CHOICES = {
    "backend": list(PRECISION),
    "precision": list(TOLERANCES),
    "backward": list(dict.fromkeys(p for m in MODELS.values() for p in m.backward_paths)),
    "tt_mode": ["metadata", "default"],
    "noc": [True, False],
    **{k: option.choices for k, option in OPTIONS.items()},
}


def catalog():
    return deepcopy(
        {
            "version": 1,
            "benchmarks": benchmark_names(),
            "models": {
                k: {
                    "sizes": m.sizes,
                    "title": m.title,
                    "vector": m.channels is None,
                    "forward_only": m.backward_paths == ("none",),
                    "backward_paths": m.backward_paths,
                    "tt_training_timeout": m.policy.training_timeout or DEFAULTS["timeout"],
                    "training_help": m.training_help,
                    "training_warning": m.policy.training_warning,
                    "noc_program_count": m.policy.noc_program_count,
                }
                for k, m in MODELS.items()
            },
            "defaults": DEFAULTS,
            "precision": PRECISION,
            "tolerances": TOLERANCES,
            "choices": {"experiment": list(MODELS), **CHOICES},
            "optimizations": {k: asdict(v) for k, v in OPTIONS.items()},
        }
    )


def check_version(data, kind):
    version = data.get("version") if isinstance(data, Mapping) else None
    if type(version) is not int or version != 1:
        raise ValueError(f"Expected a version 1 {kind}")


def preset(data):
    check_version(data, "profile preset")
    options = {k: v for k, v in data.items() if k != "version"}
    for key, value in options.items():
        if key == "experiment":
            valid = isinstance(value, str) and value in MODELS
        elif key in CHOICES:
            valid = type(value) is type(CHOICES[key][0]) and value in CHOICES[key]
        elif key in ("size", "steps", "timeout", "profiler_program_support_count"):
            valid = type(value) is int and value > 0
        elif key == "warmup":
            valid = type(value) is int and value >= 0
        elif key == "seed":
            valid = type(value) is int
        elif key in TOLERANCES["float32"]:
            valid = type(value) in (float, int) and math.isfinite(value) and value >= 0
        elif key == "tt_python":
            raise ValueError("Remove tt_python from this preset to use the source-built TT stack")
        elif key in ("reference", "name", "description"):
            valid = isinstance(value, str) and value.strip() and "\0" not in value
        else:
            raise ValueError(f"Unknown preset field: {key}")
        if not valid:
            raise ValueError(f"Invalid preset value for {key}: {value!r}")
    return options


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
        return {"version": 1, **{k: v for k, v in values.items() if v is not None}}


def load_reference(path, experiment, backward):
    """Check the CPU run when resolving a request and again when opening its files."""
    meta = load(path / "manifest.json")
    if (
        meta["backend"] != "cpu"
        or meta["status"] != "completed"
        or (experiment is not None and meta["experiment"] != experiment)
    ):
        raise ValueError("Choose a completed CPU reference for the same experiment")
    if backward is not None and (meta.get("backward") == "none") != (backward == "none"):
        raise ValueError("Reference and candidate must use the same training or inference mode")
    return meta


def resolve(output, options):
    request = {k: v for k, v in options.items() if v is not None}
    values = {**DEFAULTS, **request}
    backend = values.get("backend", "cpu")
    reference = None
    if "reference" in values:
        if "seed" in request or "size" in request:
            raise ValueError("--reference already supplies --size and --seed")
        reference = resolve_run(output, values["reference"])
        meta = load_reference(reference, request.get("experiment"), request.get("backward"))
        values.setdefault("experiment", meta["experiment"])
        if "steps" not in request:
            values["steps"] = step_counts(meta)[1]
        values.update(seed=meta["seed"], size=meta["size"])
        values.setdefault("backward", "none" if meta.get("backward") == "none" else "native")
    experiment = values.get("experiment", next(iter(MODELS)))
    model = MODELS[experiment]
    size = values.get("size", model.sizes[0])
    if size not in model.sizes:
        raise ValueError(f"{experiment} supports --size {model.sizes}")
    backward = values.get("backward", model.backward_paths[0])
    if backward not in model.backward_paths:
        raise ValueError(
            f"Unsupported backward path for {experiment}. Choose {', '.join(model.backward_paths)}"
        )
    precision = values.get("precision", PRECISION[backend])
    tt = backend == "ttsim"
    if tt and backward != "none" and "timeout" not in request:
        values["timeout"] = model.policy.training_timeout or DEFAULTS["timeout"]
    overrides = {k: request[k] for k in OPTIONS if k in request}
    count = values.get("profiler_program_support_count")
    if tt and values.get("noc") and count is None:
        default = os.environ.get(
            "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT", model.policy.noc_program_count
        )
        if default is not None:
            count = int(default)
            if count < 1:
                raise ValueError("NoC program count must be positive")
    if not tt and ("tt_mode" in request or values.get("noc") or overrides):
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
        size=size,
        precision=precision,
        backward=backward,
        tolerances={k: values.get(k, v) for k, v in TOLERANCES[precision].items()},
        reference=reference,
        timeout=values["timeout"],
        tt_mode=values["tt_mode"] if tt else None,
        optimizations=overrides,
        profiler_program_support_count=count,
        noc=values.get("noc", False),
        warmup=values.get("warmup", 0),
        description=values.get("description"),
    )


def resolve_suite_config(output, data):
    check_version(data, "suite")
    unknown = data.keys() - {
        "version",
        "profiles",
        "workers",
        "fail_fast",
        "name",
        "description",
        "baseline",
        "retry_of",
    }
    if unknown:
        raise ValueError(f"Unknown suite fields: {', '.join(sorted(unknown))}")
    if not isinstance(data.get("profiles"), list) or not data["profiles"]:
        raise ValueError("Select at least one model")
    for key in ("name", "description", "baseline", "retry_of"):
        if key in data and not isinstance(data[key], str):
            raise ValueError(f"Invalid suite {key}")
    if type(data.get("fail_fast", False)) is not bool:
        raise ValueError("Invalid fail_fast")
    n = data.get("workers", "auto")
    if n != "auto" and (type(n) is not int or n < 1):
        raise ValueError("Workers must be auto or a positive integer")
    profiles = [resolve(output, preset(item)) for item in data["profiles"]]
    names = {p.experiment for p in profiles}
    if len(profiles) != len(names) or not names.issubset(benchmark_names()):
        raise ValueError("Choose each benchmark model at most once")
    if len({p.backend for p in profiles}) != 1:
        raise ValueError("Suite models must share the same backend")
    return profiles
