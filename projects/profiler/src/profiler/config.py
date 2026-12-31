"""Resolve a capture request once, independently of terminal and desktop prompts."""

import math
import os
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

from tt_experiments import MODELS, benchmark_names
from tt_trace.artifacts import load, resolve_run, step_counts, suite_key, validate_variant
from tt_trace.patches import ALIGNED_CANDIDATES, CRANK_PREFIX, CRANK_REPOS
from tt_trace.ranking import TOLERANCES

from .frontends import FRONTENDS, selection
from .optimizations import ALL_OPTIONS, MAXIMUM_PERFORMANCE, OPTIONS, SNAPSHOT_OPTIONS
from .patches import patch_catalog, read_series, validate_selection

PRECISION = {"cpu": "float32", "ttsim": "bfloat16"}
DEFAULT_WORKERS = 6
ADAPTIVE_WORKERS = 10
DEFAULT_RAM_TARGET = 80
SCHEDULING = ("workers", "adaptive_workers", "ram_target")
DEFAULTS = {"seed": 7, "steps": 2, "timeout": None, "tt_mode": "metadata"}
CHOICES = {
    "backend": list(PRECISION),
    "frontend": list(FRONTENDS),
    "stack": list(FRONTENDS["xla"].stacks),
    "execution": list(dict.fromkeys(m for f in FRONTENDS.values() for m in f.execution)),
    "precision": list(TOLERANCES),
    "backward": list(dict.fromkeys(p for m in MODELS.values() for p in m.backward_paths)),
    "tt_mode": ["metadata", "default"],
    "noc": [True, False],
    "device_timing": [True, False],
    "jit_diagnostics": [True, False],
    "kernel_cache": ["shared", "isolated", "campaign", "transient"],
    "refresh_fixture": [True, False],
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
                    "training_help": m.training_help,
                    "training_warning": m.policy.training_warning,
                    "submodule": m.submodule,
                    "standalone_diagnostic": m.standalone_diagnostic,
                    "noc_program_count": m.policy.noc_program_count,
                }
                for k, m in MODELS.items()
            },
            "defaults": DEFAULTS,
            "frontends": {name: asdict(spec) for name, spec in FRONTENDS.items()},
            "default_workers": DEFAULT_WORKERS,
            "adaptive_workers": ADAPTIVE_WORKERS,
            "default_ram_target": DEFAULT_RAM_TARGET,
            "precision": PRECISION,
            "tolerances": TOLERANCES,
            "choices": {"experiment": list(MODELS), **CHOICES},
            "optimizations": {k: asdict(v) for k, v in OPTIONS.items()},
            "maximum_performance": MAXIMUM_PERFORMANCE,
            **patch_catalog(),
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
        elif key == "variant":
            validate_variant(value)
            continue
        elif key in CHOICES:
            valid = type(value) is type(CHOICES[key][0]) and value in CHOICES[key]
        elif key in SNAPSHOT_OPTIONS:
            valid = value in SNAPSHOT_OPTIONS[key].choices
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
        elif key in ("reference", "name", "description", "probe_relu", "probe_batchnorm"):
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
    frontend: str
    stack: str | None
    execution: str
    steps: int
    seed: int
    size: int
    precision: str
    backward: str
    tolerances: dict
    reference: Path | None
    timeout: int | None
    tt_mode: str | None
    optimizations: dict
    profiler_program_support_count: int | None
    noc: bool
    device_timing: bool
    warmup: int = 0
    description: str | None = None
    variant: str | None = None
    jit_diagnostics: bool | None = None
    probe_relu: str | None = None
    probe_batchnorm: str | None = None
    kernel_cache: str | None = None
    refresh_fixture: bool | None = None

    @property
    def key(self):
        return suite_key(self.experiment, self.variant)

    @property
    def source_stack(self):
        if self.frontend == "crank":
            return "crank"
        return self.stack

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
    frontend, execution = selection(backend, request, precision)
    stacks = FRONTENDS[frontend].stacks
    stack = request.get("stack", stacks[0] if stacks else None)
    if stack is not None and stack not in stacks:
        raise ValueError(f"Unsupported stack {stack} for {frontend}")
    if experiment == "dynamic_mlp" and execution == "compiled":
        raise ValueError("Dynamic MLP reads a Python scalar. Choose regional or eager execution.")
    if experiment == "batchnorm_check" and "steps" not in request:
        values["steps"] = 1
    if experiment == "batchnorm_check" and (
        frontend == "crank"
        or execution != "compiled"
        or values["steps"] != 1
        or values.get("warmup", 0)
        or values.get("probe_relu")
    ):
        raise ValueError(
            "BatchNorm check requires one compiled CPU or TT-XLA step without warm-up or ReLU probes"
        )
    tt = backend == "ttsim"
    if values.get("probe_relu") and (
        backward != "native"
        or execution != "compiled"
        or (frontend == "xla" and values["tt_mode"] != "metadata")
    ):
        raise ValueError("ReLU probes require compiled native training (TT-XLA needs metadata)")
    if values.get("probe_batchnorm") and (
        frontend != "crank" or execution != "compiled" or backward != "native"
    ):
        raise ValueError("BatchNorm probes require compiled TT-Crank native training")
    noc = values.get("noc", False)
    timing = values.get("device_timing", noc)
    if noc and not timing:
        raise ValueError("NoC capture requires device timing")
    overrides = {k: request[k] for k in ALL_OPTIONS if k in request}
    if frontend == "crank":
        if "tt_mode" in request or overrides.keys() - {"optimization_level"}:
            raise ValueError("TT-Crank accepts only the optimization level as a compiler setting")
        if execution == "eager" and overrides:
            raise ValueError("TT-Crank optimization levels require compiled or regional execution")
        if backward == "matmul":
            raise ValueError("TT-Crank requires native backward or inference")
    if overrides.get("aot_autograd") is False and backward != "none":
        raise ValueError("Disabling AOTAutograd requires inference")
    if overrides.get("lazy_execution") and (values["tt_mode"] != "metadata" or backward != "none"):
        raise ValueError("Lazy execution requires metadata mode and inference")
    if "weight_dtype" in overrides and (precision != "bfloat16" or backward != "none"):
        raise ValueError("Weight conversion requires BF16 inference")
    if "sdpa_precision" in overrides and precision != "bfloat16":
        raise ValueError("SDPA precision trials require BF16")
    if overrides.get("const_eval") is False and "const_eval_inputs_to_system_memory" in overrides:
        raise ValueError("Constant input placement requires constant evaluation")
    if overrides.get("nhwc_input") and (backward != "none" or model.channels is None):
        raise ValueError("NHWC input packing requires image inference")
    if "conv_full_inner" in overrides and overrides.get("conv_tuning") in ("reuse", "full-inner"):
        raise ValueError("Use conv_full_inner with buffering or the default convolution policy")
    if overrides.get("conv_tuning") == "reuse" and overrides.get("conv_split_reader") is False:
        raise ValueError("Activation reuse needs a split reader")
    if overrides.get("conv_shards") == "auto-grid" and (
        precision != "bfloat16" or overrides.get("math_fidelity") != "hifi4"
    ):
        raise ValueError("Automatic grid scoring requires BF16 and explicit HiFi4")
    count = values.get("profiler_program_support_count")
    if tt and timing and count is None:
        default = os.environ.get(
            "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT", model.policy.noc_program_count
        )
        if default is not None:
            count = int(default)
            if count < 1:
                raise ValueError("Profiler program count must be positive")
    if not tt and (
        "tt_mode" in request
        or timing
        or overrides
        or values.get("jit_diagnostics")
        or "kernel_cache" in request
    ):
        raise ValueError("TT-specific options require --backend ttsim")
    if count is not None and not timing:
        raise ValueError("--profiler-program-support-count requires --noc or benchmark mode")
    if overrides.get("const_eval") is False and "const_eval_cpu" in overrides:
        raise ValueError("CPU constant evaluation requires constant evaluation")
    for key, value in overrides.items():
        minimum = ALL_OPTIONS[key].min_level
        if value is not False and overrides.get("optimization_level", 0) < minimum:
            raise ValueError(f"{key} requires optimization level {minimum} or higher")
    return Profile(
        name=values.get("name"),
        experiment=experiment,
        variant=values.get("variant"),
        jit_diagnostics=values.get("jit_diagnostics"),
        probe_relu=values.get("probe_relu"),
        probe_batchnorm=values.get("probe_batchnorm"),
        kernel_cache=values.get("kernel_cache"),
        refresh_fixture=values.get("refresh_fixture"),
        backend=backend,
        frontend=frontend,
        stack=stack,
        execution=execution,
        steps=values["steps"],
        seed=values["seed"],
        size=size,
        precision=precision,
        backward=backward,
        tolerances={k: values.get(k, v) for k, v in TOLERANCES[precision].items()},
        reference=reference,
        timeout=values["timeout"],
        tt_mode=values["tt_mode"] if frontend == "xla" else None,
        optimizations=overrides,
        profiler_program_support_count=count,
        noc=noc,
        device_timing=timing,
        warmup=values.get("warmup", 0),
        description=values.get("description"),
    )


def default_workers(data):
    return ADAPTIVE_WORKERS if data.get("adaptive_workers") else DEFAULT_WORKERS


def validate_scheduling(data):
    n = data.get("workers", "auto")
    if n != "auto" and (type(n) is not int or n < 1):
        raise ValueError("Workers must be auto or a positive integer")
    if type(data.get("adaptive_workers", False)) is not bool:
        raise ValueError("adaptive_workers must be a boolean")
    if "ram_target" in data:
        if type(data["ram_target"]) is not int or not 1 <= data["ram_target"] <= 90:
            raise ValueError("ram_target must be an integer from 1 to 90 percent")
        if not data.get("adaptive_workers"):
            raise ValueError("ram_target requires adaptive_workers")


def resolve_suite_config(output, data):
    check_version(data, "suite")
    unknown = data.keys() - {
        "version",
        "profiles",
        *SCHEDULING,
        "fail_fast",
        "name",
        "description",
        "baseline",
        "retry_of",
        "performance_patches",
        "patch_snapshot",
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
    validate_scheduling(data)
    profiles = [resolve(output, preset(item)) for item in data["profiles"]]
    standalone = len(profiles) == 1 and MODELS[profiles[0].experiment].standalone_diagnostic
    models = (MODELS[p.experiment] for p in profiles)
    if not standalone and any(not m.benchmark and not m.submodule for m in models):
        raise ValueError("Choose benchmark models or layer diagnostics for suites")
    if len({p.key for p in profiles}) != len(profiles):
        raise ValueError("Give repeated benchmark models distinct variant names")
    if len({p.backend for p in profiles}) != 1:
        raise ValueError("Suite models must share the same backend")
    if len({p.frontend for p in profiles}) != 1:
        raise ValueError("Suite models must share the same frontend")
    if len({p.stack for p in profiles}) != 1:
        raise ValueError("Suite models must share the same stack")
    validate_selection(data)
    names = data.get("performance_patches", [])
    if names and profiles[0].frontend == "crank":
        if not all(name.startswith(CRANK_PREFIX) for name in names):
            raise ValueError("TT-Crank accepts only crank- candidate fixes")
        kinds = {}
        _, files = read_series(data, output, kinds=kinds)
        if set(kinds.values()) != {"candidate"} or any(
            path.split("/")[1] not in CRANK_REPOS for path in files
        ):
            raise ValueError("TT-Crank candidates must target tt-mlir or tt-metal")
    elif any(name.startswith(CRANK_PREFIX) for name in names):
        raise ValueError("Crank candidate fixes require --frontend crank")
    aligned = ALIGNED_CANDIDATES.intersection(names)
    if aligned and profiles[0].stack != "aligned":
        raise ValueError(f"The {min(aligned)} candidate requires --stack aligned")
    if "aligned-segmented-halo" in aligned and "aligned-native-halo" not in aligned:
        raise ValueError("aligned-segmented-halo requires --candidate aligned-native-halo")
    if data.get("performance_patches") and profiles[0].backend != "ttsim":
        raise ValueError("Optional patches require a TT-Sim suite")
    return profiles
