"""Inspect one catalogue selection without opening the trace or its link report."""

import re
from dataclasses import dataclass
from zipfile import BadZipFile, ZipFile

from tt_trace.artifacts import step_counts
from tt_trace.benchmarks import metric
from tt_trace.checks import read_checks
from tt_trace.compact import SNAPSHOT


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
            return missing, missing, missing, missing
    else:
        has_noc = any((path / "traces/noc").glob("noc_trace_dev*_ID*.json"))
        has_timing = (path / "traces/metal/.logs/profile_log_device.csv").is_file()
    if not has_timing:
        timing = Feature("Missing", "No device timing file. Use Benchmark or Full capture.")
    elif not meta.get("benchmark"):
        timing = Feature("Partial", "Timing file present. Coverage unknown.")
    if not has_noc:
        missing = Feature("Missing", "No recorded NoC trace. Use Full capture for NoC data.")
        return timing, missing, missing, missing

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
    return timing, flows, demand, cores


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


def captured_data(path, meta):
    cpu = meta.get("backend") == "cpu"
    if cpu:
        timing = flows = demand = cores = Feature("N/A", "CPU capture.")
    else:
        timing, flows, demand, cores = device_features(path, meta)
    memory = path / "traces/allocations.csv"
    allocations = False
    if memory.is_file():
        with memory.open("rb") as stream:
            next(stream, None)
            allocations = bool(stream.read(1))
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
        "Memory": Feature("Available", "Recorded allocations.")
        if allocations
        else Feature("Missing", "No allocation records."),
        "Compiler IR": Feature("Available", "Saved MLIR files.")
        if ir
        else (
            Feature("N/A", "CPU capture.") if cpu else Feature("Missing", "No saved MLIR files.")
        ),
        "Source attribution": source,
        "Output checks": outputs,
        "Gradients": Feature("N/A", "Inference only.")
        if meta.get("backward") == "none"
        else gradients,
    }
