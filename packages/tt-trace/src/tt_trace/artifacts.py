"""On-disk format shared by the runner, isolated workers and offline readers."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

# Editable installs and the Podman worker need the checkout even when cwd
# is inside a run. Installed wheels and standalone viewers use the launch dir.
WORKSPACE = next(
    (p for p in Path(__file__).resolve().parents if (p / "revisions.lock").is_file()),
    Path.cwd(),
)
OUTPUT = WORKSPACE / "output"
METAL = OUTPUT / "upstream/tt-metal"
TOOLCHAINS = OUTPUT / "toolchains"
SIMULATOR = TOOLCHAINS / "ttsim/blackhole"
# The run store follows the launch directory, including for installed CLIs.
DEFAULT_RUNS = Path("output/runs")
RUN_FORMAT = 2
READABLE_FORMATS = (1, RUN_FORMAT)


def step_counts(meta):
    """Return warm-up, measured and total counts for both manifest formats."""
    warmup = meta.get("warmup_steps", meta.get("warmup", 0))
    total = meta.get("total_steps", meta.get("steps", 0))
    return warmup, meta.get("measured_steps", total - warmup), total


def saved_profile(meta):
    """Extract a version 1 preset without carrying over consent or execution results."""
    if meta.get("format") not in READABLE_FORMATS:
        raise ValueError("Unsupported run format")
    labels = {k: meta[k] for k in ("name", "description") if meta.get(k)}
    if "profile" in meta:
        preset = dict(meta["profile"])
        for key in ("name", "description"):
            if key in meta:
                preset.pop(key, None)
        return {**preset, **labels}
    keys = (
        "experiment",
        "backend",
        "precision",
        "backward",
        "tt_mode",
        "noc",
        "profiler_program_support_count",
        "timeout",
    )
    values = {k: meta[k] for k in keys if meta.get(k) is not None}
    warmup, measured, _ = step_counts(meta)
    values.update(version=1, steps=measured, warmup=warmup)
    values.update(meta.get("tolerances", {}))
    values.update(meta.get("optimizations", {"fp32_acc": True} if meta.get("fp32_acc") else {}))
    if meta.get("reference"):
        values["reference"] = meta["reference"]
    else:
        values.update(seed=meta["seed"], size=meta["size"])
    return {**values, **labels}


def suite_profile(path, *, retry=False):
    state = load(path / "suite.json")
    values = load(path / "configuration.json")
    for key in ("name", "description"):
        if key in state:
            if state[key]:
                values[key] = state[key]
            else:
                values.pop(key, None)
    if retry:
        values["profiles"] = [
            p for p in values["profiles"] if state["models"][p["experiment"]]["status"] != "passed"
        ]
        values["retry_of"] = path.name
    return values


def save(path, data):
    # Readers can follow a live suite without observing a truncated manifest.
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as stream:
        temp = Path(stream.name)
        stream.write(text)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load(path):
    return json.loads(path.read_text())


def append(path, data):
    # Close after every record so partial runs survive a native error.
    with path.open("a") as stream:
        print(json.dumps(data, allow_nan=False), file=stream)


def new_folder(output, kind, label):
    stamp = datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%SZ")
    slug = re.sub("[^a-z0-9]+", "-", label.lower())[:48].strip("-") or kind
    path = output.resolve() / kind / f"{stamp}_{slug}_{uuid4().hex[:8]}"
    path.mkdir(parents=True)
    (path / "logs").mkdir()
    return path


def new_run(output, experiment, backend, *, suite=None):
    if suite:
        path = suite / "models" / experiment
        path.mkdir(parents=True)
    else:
        path = new_folder(output, "single", f"{experiment}-{backend}")
    for name in ("inputs", "graphs", "traces", "tensors", "reports", "logs"):
        (path / name).mkdir(exist_ok=True)
    return path


def run_id(path):
    if path.parent.name == "models" and (path.parents[1] / "suite.json").is_file():
        return f"{path.parents[1].name}:{path.name}"
    return path.name


def run_files(output):
    yield from output.glob("*/*/manifest.json")  # singles and legacy model directories
    yield from output.glob("suites/*/models/*/manifest.json")


def sort_key(path):
    name = run_id(path)
    if re.match(r"\d{4}-\d\d-\d\d_", name):
        return name[:20].replace("-", "").replace("_", "T") + name[20:]
    return name


def resolve_suite(output, value):
    path = Path(value)
    if not (path / "suite.json").is_file() and path.name == str(value):
        path = output / "suites" / path
    if not (path / "suite.json").is_file():
        raise ValueError(f"Unknown suite: {value}")
    return path.resolve()


def resolve_run(output, value):
    path = Path(value)
    if (path / "manifest.json").is_file():
        return path.resolve()
    choices = [p.parent for p in run_files(output) if run_id(p.parent) == str(value)]
    if len(choices) != 1:
        raise ValueError(f"Expected one run matching {value!r}, found {len(choices)}")
    return choices[0].resolve()
