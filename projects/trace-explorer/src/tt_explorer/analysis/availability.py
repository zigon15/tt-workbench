"""Capture indicators for one selected model. Defer expensive checks on older traces."""

import csv
import re
from dataclasses import dataclass
from zipfile import BadZipFile, ZipFile

from yaml import YAMLError

from tt_memory import read_locations
from tt_memory.occupancy import Occupancy
from tt_trace.artifacts import load, step_counts
from tt_trace.benchmarks import metric
from tt_trace.checks import read_checks
from tt_trace.compact import SNAPSHOT
from tt_trace.noc import residency_coverage, residency_totals, topology_for_run
from tt_trace.traces import separate_mock_dispatches


@dataclass(frozen=True)
class Feature:
    state: str
    detail: str


def coverage(count, total, what):
    if not count:
        return Feature("Missing", f"No {what}.")
    if not total:
        return Feature("Partial", f"{count:,} {what}. Total coverage unknown.")
    return Feature("Available" if count == total else "Partial", f"{count:,}/{total:,} {what}.")


def recorded(meta, metric_key, counter, what):
    samples = [s for s in meta.get("benchmark", {}).get("samples", []) if s["phase"] == "step"]
    if samples and all(s.get(counter) is not None for s in samples):
        total = sum(s["calls"] for s in samples) if all(s.get("calls") for s in samples) else None
        return coverage(sum(s[counter] for s in samples), total, f"measured calls with {what}")
    stats = metric(meta, "step", metric_key)
    return coverage(stats.get("covered"), stats.get("steps"), f"measured steps with {what}")


def noc_counts(path, meta):
    counts = meta.get("noc_coverage")
    if counts is not None:
        return counts["dispatches"], meta["events"], counts["timed"], counts["transfers"]
    # Older runs, including archives, have marker coverage only in the short report.
    summary = path / "reports/summary.md"
    if summary.is_file():
        match = re.search(
            r"^- NoC records for (\d+)/(\d+) dispatches; (\d+) with complete timing",
            summary.read_text(),
            re.MULTILINE,
        )
        if match:
            groups, total, timed = map(int, match.groups())
            return groups, total, timed, None
    return None


def device_features(path, meta):
    timing = recorded(meta, "cycles", "timed_calls", "device timings")
    cores = recorded(meta, "core_pct", "core_calls", "core activity")
    if meta.get("archive"):
        try:
            with ZipFile(path / SNAPSHOT) as archive:
                names = archive.namelist()
                has_noc = any(name.startswith("noc/noc_trace_dev") for name in names)
                has_timing = "measurements.json" in names
        except (OSError, BadZipFile):
            missing = Feature("Missing", "Measurement archive missing or unreadable.")
            return missing, missing, missing, missing, False
    else:
        has_noc = any((path / "traces/noc").glob("noc_trace_dev*_ID*.json"))
        has_timing = (path / "traces/metal/.logs/profile_log_device.csv").is_file()
    if not has_timing:
        timing = Feature("Missing", "No device timing file. Use Benchmark or Full capture.")
    elif not meta.get("benchmark"):
        timing = Feature("Partial", "Timing file present. Coverage unknown.")
    if not has_noc:
        missing = Feature("Missing", "No recorded NoC trace. Use Full capture for NoC data.")
        return timing, missing, missing, missing, False

    flows = recorded(meta, "payload_bytes", "traffic_calls", "NoC records")
    demand = Feature("Partial", "NoC records present. Kernel marker coverage unknown.")
    counts = noc_counts(path, meta)
    if counts:
        groups, total, timed, transfers = counts
        flows = coverage(groups, total, "dispatches with NoC records")
        demand = coverage(timed, total, "dispatches with complete NoC kernel timing")
        if groups and not timed:
            demand = Feature("Missing", "Link demand requires complete BRISC/NCRISC kernel timing.")
        if transfers == 0 or (
            transfers is None and metric(meta, "step", "payload_bytes").get("max") == 0
        ):
            flows = demand = Feature("Missing", "No payload transfers recorded.")
        elif transfers:
            flows = Feature(flows.state, f"{flows.detail} {transfers:,} transfers.")
    elif not meta.get("benchmark"):
        cores = flows = Feature("Partial", "NoC trace present. Coverage unknown.")
    elif flows.state == "Missing":
        demand = flows
    return timing, flows, demand, cores, True


def check_features(path, meta):
    try:
        checks = read_checks(path)
    except (OSError, ValueError):
        missing = Feature("Missing", "Cannot read the saved numerical checks.")
        return missing, missing
    steps = step_counts(meta)[2]
    rows = checks.get("tensors", [])

    def check_phase(row):
        return row.get("phase") or (
            "backward" if row.get("tensor", "").endswith(".grad") else "forward"
        )

    def phase_checks(phase, label):
        selected = [r for r in rows if check_phase(r) == phase]
        measured = [
            r for r in selected if r.get("reason") not in ("missing result", "missing reference")
        ]
        feature = coverage(len({r.get("step") for r in measured}), steps, f"steps with {label}")
        if measured and len(measured) < len(selected):
            return Feature("Partial", f"{feature.detail} Some tensors were missing.")
        return feature

    return phase_checks("forward", "output checks"), phase_checks("backward", "gradient checks")


CHECKING = Feature("Checking", "Checking recorded memory data…")
OCCUPANCY = "Memory occupancy"
RESIDENCY = "Data residency"


def residency_feature(counts):
    addressed, total = counts.get("addressed", 0), counts.get("transfers", 0)
    dispatches, selected = counts.get("dispatches", 0), counts.get("selected", 0)
    reserve, push, pop = (counts.get(k, 0) for k in ("reserve", "push", "pop"))
    detail = (
        f"{addressed:,}/{total:,} transfers with both addresses · "
        f"{dispatches:,}/{selected:,} dispatches with records.\n"
        f"Circular buffers: reserve {reserve:,} · push {push:,} · pop {pop:,}."
    )
    if not (addressed or reserve or push or pop):
        return Feature("Missing", detail + "\nUse data-residency tracing to see consumption.")
    complete = dispatches == selected and addressed == total and all((selected, reserve, push, pop))
    if not pop:
        detail += "\nNo recorded pops to show data consumption."
    return Feature("Available" if complete else "Partial", detail)


def occupancy_feature(path, chip, events, mocks):
    _, cores, channels = read_locations(path / "traces/allocations.csv", mocks)
    index = Occupancy(path / "traces/metal/memory.jsonl", chip, mocks, cores, channels)
    samples = [index.sample(e) for e in events]
    located = sum(s.located for s in samples)
    if not located:
        return Feature("Missing", "No valid per-bank samples matched a recorded dispatch.")
    l1 = sum(bool(s.cores) for s in samples)
    dram = sum(bool(s.channels) for s in samples)
    complete = l1 == dram == len(events) and not index.rejected
    detail = f"Dispatches with L1 samples: {l1:,}/{len(events):,} · GDDR: {dram:,}/{len(events):,}."
    if index.rejected:
        detail += f" Rejected records: {index.rejected:,}."
    return Feature("Available" if complete else "Partial", detail)


def inspect_memory(path, meta, pending, cancelled=lambda: False):
    """Use the same dispatch matching and coverage counters as tt-profile memory."""
    result = {}
    meta = meta.copy()
    errors = (
        OSError,
        ValueError,
        LookupError,
        TypeError,
        AttributeError,
        BadZipFile,
        csv.Error,
        YAMLError,
    )
    try:
        chip = topology_for_run(path)
        events = load(path / "reports/events.json")
        separate_mock_dispatches(path, meta, events, [])
        events = [e for e in events if e.get("dispatch_id") is not None]
    except errors:
        return {k: Feature("Partial", "Could not verify dispatch coverage.") for k in pending}
    if not chip or not chip.captured:
        return {k: Feature("Partial", "Missing saved chip descriptor.") for k in pending}
    if OCCUPANCY in pending:
        try:
            result[OCCUPANCY] = occupancy_feature(path, chip, events, meta.get("mock_meshes", []))
        except errors:
            result[OCCUPANCY] = Feature("Partial", "Could not verify per-bank samples.")

    def records():
        for _, row in residency_coverage(path, events, chip):
            if cancelled():
                return
            yield row

    if RESIDENCY in pending and not cancelled():
        try:
            result[RESIDENCY] = residency_feature(residency_totals(records(), events))
        except errors:
            result[RESIDENCY] = Feature(
                "Partial", "Could not verify recorded NoC and buffer events."
            )
    return result


def memory_features(path, meta, has_noc, quick):
    allocation = Feature("Missing", "No allocation records.")
    located = False
    memory = path / "traces/allocations.csv"
    if memory.is_file():
        try:
            with memory.open(newline="") as stream:
                rows = csv.DictReader(stream)
                mocks = tuple(f"Device {m} " for m in meta.get("mock_meshes", []))
                if any(row.get("pool") and not row["pool"].startswith(mocks) for row in rows):
                    allocation = Feature("Available", "Recorded allocation lifetimes.")
                    located = bool({"core_x", "channel"}.intersection(rows.fieldnames))
        except (OSError, ValueError, csv.Error):
            allocation = Feature("Partial", "Could not verify allocation records.")
    if meta.get("backend") == "cpu":
        occupancy = residency = Feature("N/A", "CPU capture.")
    else:
        banks = path / "traces/metal/memory.jsonl"
        occupancy = (
            CHECKING
            if located or (banks.is_file() and banks.stat().st_size)
            else Feature("Missing", "No per-bank samples. Use memory-occupancy tracing.")
        )
        if not has_noc:
            residency = Feature("Missing", "No recorded NoC or circular buffer events.")
        elif isinstance(meta.get("residency_coverage"), dict):
            residency = residency_feature(meta["residency_coverage"])
        else:
            residency = CHECKING
    features = {"Memory allocations": allocation, OCCUPANCY: occupancy, RESIDENCY: residency}
    if not quick and (pending := [key for key, value in features.items() if value is CHECKING]):
        features.update(inspect_memory(path, meta, pending))
    return features


def captured_data(path, meta, *, quick=False):
    cpu = meta.get("backend") == "cpu"
    if cpu:
        timing = flows = demand = cores = Feature("N/A", "CPU capture.")
        has_noc = False
    else:
        timing, flows, demand, cores, has_noc = device_features(path, meta)
    ir = any(p.stat().st_size for p in (path / "graphs/irs").glob("*.mlir"))
    counts = meta.get("attribution", {})
    source = coverage(counts.get("source"), meta.get("events"), "source-attributed calls")
    if not counts and (path / "reports/associations.json").is_file():
        with (path / "reports/associations.json").open("rb") as stream:
            if re.match(rb"\s*\[\s*\{", stream.read(256)):
                source = Feature("Partial", "Source associations present. Coverage unknown.")
    outputs, gradients = check_features(path, meta)
    return {
        "Device timing": timing,
        "NoC flows": flows,
        "Link demand": demand,
        "Core activity": cores,
        "Compiler IR": Feature("Available", "Saved MLIR files.")
        if ir
        else (
            Feature("N/A", "CPU capture.") if cpu else Feature("Missing", "No saved MLIR files.")
        ),
        **memory_features(path, meta, has_noc, quick),
        "Source attribution": source,
        "Output checks": outputs,
        "Gradients": Feature("N/A", "Inference only.")
        if meta.get("backward") == "none"
        else gradients,
    }
