"""On-disk format shared by the runner, isolated workers and offline readers."""

import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .layout import output_paths, read_stores, run_store, xla_root

# Editable installs and the Podman worker need the checkout even when cwd
# is inside a run. Installed wheels and standalone viewers use the launch dir.
WORKSPACE = next(
    (p for p in Path(__file__).resolve().parents if (p / "revisions.lock").is_file()),
    Path.cwd(),
)
OUTPUT, SHARED_OUTPUT = output_paths(WORKSPACE)
XLA_ROOT = xla_root(OUTPUT)
METAL = XLA_ROOT / "upstream/tt-metal"
TOOLCHAINS = OUTPUT / "toolchains"
SIMULATOR = XLA_ROOT / "toolchains/ttsim/blackhole"
# Standalone installations retain their launch-directory default.
DEFAULT_RUNS = (
    SHARED_OUTPUT / run_store(WORKSPACE)
    if SHARED_OUTPUT.parent != WORKSPACE
    else Path("output/runs")
)
RUN_FORMAT = 2
READABLE_FORMATS = (1, RUN_FORMAT)


def validate_variant(variant):
    if not isinstance(variant, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", variant):
        raise ValueError(
            "Use 1–64 letters, digits, _ or - for a variant, starting with a letter or digit"
        )


def suite_key(experiment, variant=None):
    """Stable job ID, also used as a directory name. Keep legacy IDs unchanged."""
    if variant is None:
        return experiment
    validate_variant(variant)
    return f"{experiment}--{variant}"


def profile_key(profile):
    return suite_key(profile["experiment"], profile.get("variant"))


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
        "variant",
        "backend",
        "frontend",
        "execution",
        "precision",
        "backward",
        "tt_mode",
        "noc",
        "device_timing",
        "jit_diagnostics",
        "probe_relu",
        "probe_batchnorm",
        "kernel_cache",
        "refresh_fixture",
        "profiler_program_support_count",
        "timeout",
    )
    values = {k: meta[k] for k in keys if meta.get(k) is not None}
    if meta.get("stack") == "reference":
        # Keep offline exports distinct. The current compiler cannot run these pins.
        values["stack"] = "reference"
    warmup, measured, _ = step_counts(meta)
    values.update(version=1, steps=measured, warmup=warmup)
    values.update(meta.get("tolerances", {}))
    values.update(meta.get("optimizations", {"fp32_acc": True} if meta.get("fp32_acc") else {}))
    if meta.get("reference"):
        values["reference"] = meta["reference"]
    else:
        values.update(seed=meta["seed"], size=meta["size"])
    preset = {**values, **labels}
    provenance = meta.get("provenance", {})
    if patches := provenance.get("performance_patches"):
        # A model taken out of a patched suite still needs the suite's patches.
        return {
            "version": 1,
            "profiles": [preset],
            "performance_patches": patches["sets"],
            "patch_snapshot": {"suite": provenance["suite_id"], "sha256": patches["sha256"]},
        }
    return preset


def suite_profile(path, *, retry=False):
    state = load(path / "suite.json")
    values = load(path / "configuration.json")
    patches = state.get("provenance", {}).get("performance_patches")
    if patches and (
        values.get("performance_patches") != patches["sets"]
        or values.get("patch_snapshot") != {"suite": path.name, "sha256": patches["sha256"]}
    ):
        raise ValueError("The saved patch selection does not match this suite")
    for key in ("name", "description"):
        if key in state:
            if state[key]:
                values[key] = state[key]
            else:
                values.pop(key, None)
    if retry:
        values["profiles"] = [
            p for p in values["profiles"] if state["models"][profile_key(p)]["status"] != "passed"
        ]
        values["retry_of"] = path.name
    return values


@dataclass(frozen=True)
class SuiteRerun:
    """An explicit request to append captures, never inferred from a saved preset."""

    suite_id: str
    models: tuple[str, ...]

    def folder(self, output):
        root = output.resolve() / "suites"
        path = root / self.suite_id
        if (
            not self.suite_id
            or self.suite_id in (".", "..")
            or Path(self.suite_id).name != self.suite_id
            or root.is_symlink()
            or path.is_symlink()
            or any(
                not (path / file).is_file() or (path / file).is_symlink()
                for file in ("suite.json", "configuration.json")
            )
            or (path / "reruns").is_symlink()
        ):
            raise ValueError("Choose a saved suite in this run store")
        return path

    def configuration(self, output):
        path = self.folder(output)
        state = load(path / "suite.json")
        if state.get("version") != 1 or state.get("suite_id") != path.name:
            raise ValueError("Invalid suite identity or version")
        if state["status"] in ("running", "queued") or any(
            job["status"] in ("running", "queued") for job in state["models"].values()
        ):
            raise ValueError("Cannot rerun an active suite")
        for name, job in state["models"].items():
            manifest = model_path(path, name, job) / "manifest.json"
            if manifest.is_file() and load(manifest).get("status") in ("running", "queued"):
                raise ValueError("Cannot rerun an active suite")
        names = set(self.models)
        if not names or len(names) != len(self.models) or not names <= state["models"].keys():
            raise ValueError("Select one or more distinct models from this suite")
        config = suite_profile(path)
        if config.get("performance_patches") and not state.get("provenance", {}).get(
            "performance_patches"
        ):
            raise ValueError("Cannot rerun without the suite's original performance patch snapshot")
        config["profiles"] = [p for p in config["profiles"] if profile_key(p) in names]
        if {profile_key(p) for p in config["profiles"]} != names:
            raise ValueError("Missing saved settings for a selected model")
        return config


@contextmanager
def suite_lock(folder):
    """Serialize writers on the directory, since suite.json is atomically replaced."""
    import fcntl

    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another operation is updating this suite") from None
        yield folder
    finally:
        os.close(fd)


def model_path(suite, name, job):
    """Resolve an original capture or a later attempt within this suite."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid model directory")
    if "rerun_id" in job:
        batch = job["rerun_id"]
        if not isinstance(batch, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", batch):
            raise ValueError("Invalid rerun directory")
        suite = suite / "reruns" / batch
    return suite / "models" / name


def suite_for_run(path):
    if path.parent.name != "models" or not (path.parents[1] / "suite.json").is_file():
        return None
    folder = path.parents[1]
    if folder.parent.name == "reruns" and (folder.parents[1] / "suite.json").is_file():
        return folder.parents[1]
    return folder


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
    if suite := suite_for_run(path):
        suffix = "" if suite == path.parents[1] else f"@{path.parents[1].name}"
        return f"{suite.name}:{path.name}{suffix}"
    return path.name


def run_files(output):
    yield from output.glob("*/*/manifest.json")  # singles and legacy model directories
    yield from output.glob("suites/*/models/*/manifest.json")
    yield from output.glob("suites/*/reruns/*/models/*/manifest.json")


def sort_key(path):
    name = run_id(path)
    if path.parent.name == "models" and path.parents[1].parent.name == "reruns":
        name = path.parents[1].name
    if re.match(r"\d{4}-\d\d-\d\d_", name):
        return name[:20].replace("-", "").replace("_", "T") + name[20:]
    return name


def saved_suite(output, name):
    """Find an ID across linked stores without interpreting it as a filesystem path."""
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Invalid suite ID")
    options = [root / "suites" / name for root in read_stores(output)]
    matches = [p for p in options if (p / "suite.json").is_file()]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous suite ID: {name}. Choose an explicit path.")
    return matches[0] if matches else options[0]


def resolve_suite(output, value, *, linked=True):
    path = Path(value)
    if not (path / "suite.json").is_file() and path.name == str(value):
        path = saved_suite(output, path.name) if linked else output / "suites" / path
    if not (path / "suite.json").is_file():
        raise ValueError(f"Unknown suite: {value}")
    return path.resolve()


def resolve_run(output, value):
    path = Path(value)
    if (path / "manifest.json").is_file():
        return path.resolve()
    choices = [
        p.parent
        for store in read_stores(output)
        for p in run_files(store)
        if run_id(p.parent) == str(value)
    ]
    if len(choices) != 1:
        raise ValueError(f"Expected one run matching {value!r}, found {len(choices)}")
    return choices[0].resolve()
