"""On-disk format shared by the runner, isolated workers and offline readers."""

import json
from datetime import UTC, datetime
from pathlib import Path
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


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load(path):
    return json.loads(path.read_text())


def append(path, data):
    # Close after every record so partial runs survive a native error.
    with path.open("a") as stream:
        print(json.dumps(data, allow_nan=False), file=stream)


def new_run(output, experiment, backend):
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = output.resolve() / experiment / f"{stamp}_{backend}_{uuid4().hex[:8]}"
    path.mkdir(parents=True)
    for name in ("inputs", "graphs", "traces", "tensors", "reports", "logs"):
        (path / name).mkdir()
    return path


def resolve_run(output, value):
    path = Path(value)
    if (path / "manifest.json").is_file():
        return path.resolve()
    choices = [p.parent for p in output.glob("*/*/manifest.json") if p.parent.name == value]
    if len(choices) != 1:
        raise ValueError(f"Expected one run matching {value!r}, found {len(choices)}")
    return choices[0].resolve()
