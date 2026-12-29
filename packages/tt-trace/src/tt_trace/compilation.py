"""Read compiler counters independently of dispatch and step timing."""

import math
import re
from collections import Counter

from .artifacts import load, resolve_run, resolve_suite, step_counts
from .benchmarks import host_times, metric
from .campaigns import read_campaign, store_path
from .ranking import candidates

_STATS = re.compile(r"JIT cache stats: (\d+)/(\d+) hits .*?\[(\d+) cached, (\d+) build-once dedup")
_REASONS = {
    "Build state hash mismatch in": "recipe_changed",
    "no longer exists.": "dependency_missing",
    "cannot be read.": "dependency_unreadable",
    "has changed.  Old hash:": "dependency_changed",
    "Dependency hash file": "sidecar_missing",
    "dependency hash file is malformed": "sidecar_malformed",
}
_UNITS = {"d": 86400, "h": 3600, "m": 60, "s": 1, "ms": 1e-3, "us": 1e-6}


def _metal(path):
    result, reasons = {}, Counter()
    if not path.is_file():
        return result
    with path.open(errors="replace") as stream:
        for line in stream:
            if "JIT cache stats:" in line:
                # The process-level summary is cumulative; use the last complete one.
                if match := _STATS.search(line):
                    hits, total, cached, dedup = map(int, match.groups())
                    if 0 <= hits <= total and total:
                        result.update(
                            jit_hits=hits,
                            jit_requests=total,
                            jit_misses=total - hits,
                            jit_hit_pct=100 * hits / total,
                            jit_cached_objects=cached,
                            jit_build_once_dedup=dedup,
                        )
            elif "BuildKernels" in line:
                for text, reason in _REASONS.items():
                    if text in line:
                        reasons[reason] += 1
                        break
                if match := re.search(
                    r"JIT telemetry \[JitBuildState::build\]: count=\d+, total=(\d+(?:\.\d+)?)ms",
                    line,
                ):
                    result["jit_build_accumulated_s"] = float(match[1]) / 1000
    if reasons:
        result["jit_diagnostics"] = dict(reasons)
    return result


def _xla(path):
    """Older captures have only XLA's rounded, human-readable accumulators."""
    result = {}
    if not path.is_file():
        return result
    text = path.read_text(errors="replace")
    for counter in ("CachedCompile", "UncachedCompile"):
        if match := re.search(rf"Counter: {counter}\s+Value: (\d+)", text):
            result[f"xla_{counter.removesuffix('Compile').lower()}"] = int(match[1])
    for name in ("Compile", "Execute"):
        match = re.search(rf"Metric: {name}Time\s+TotalSamples: \d+\s+Accumulator: (\S+)", text)
        if not match:
            continue
        parts = re.findall(r"(\d+(?:\.\d+)?)(ms|us|d|h|m|s)", match[1])
        if "".join(a + b for a, b in parts) == match[1]:
            seconds = sum(float(a) * _UNITS[b] for a, b in parts)
            if math.isfinite(seconds):
                result[f"xla_{name.lower()}_s"] = seconds
    return result


def collect(run, cfg):
    result = {**_metal(run / "logs/worker.log"), **_xla(run / "logs/xla-metrics.txt")}
    if (native := run / "logs/compilation.json").is_file():
        result.update(load(native))
    times = host_times(run)
    warm, _, total = step_counts(cfg)
    phases = ("forward",) if cfg.get("backward") == "none" else ("forward", "backward")
    for key, steps in (("warmup_s", range(warm)), ("measured_s", range(warm, total))):
        values = [times.get((step, phase)) for step in steps for phase in phases]
        if values and all(type(v) is int and v >= 0 for v in values):
            result[key] = sum(values) / 1e9
    return result


def row(run, meta, excluded):
    info = meta.get("provenance", {})
    stats = meta.get("compilation")
    return {
        "stage": info.get("campaign_stage"),
        "run_id": meta.get("run_id"),
        "workers": info.get("workers"),
        "slot": info.get("slot"),
        "build_id": info.get("build_id"),
        "stack_prepare_s": info.get("stack_prepare_s"),
        "fixture_sha256": meta.get("fixture_sha256"),
        "eager_sha256": meta.get("eager_sha256"),
        "peak_host_rss_bytes": meta.get("peak_host_rss_bytes"),
        "reservation_gib": info.get("reservation_gib"),
        "async_reports": info.get("async_reports", False),
        "report_peak_bytes": meta.get("host_rss_by_stage", {}).get("report"),
        "memory_budget_gib": info.get("memory_budget_gib"),
        "adaptive_workers": info.get("adaptive_workers", False),
        "ram_target": info.get("ram_target"),
        "history_samples": info.get("history_samples"),
        "historical_peak_bytes": info.get("historical_peak_bytes"),
        "span_cycles": metric(meta, "step", "span_cycles").get("median"),
        "excluded": excluded,
        **(stats if stats is not None else collect(run, meta)),
    }


def rows(output, name):
    if (output / "campaigns" / name / "campaign.json").is_file():
        campaign = read_campaign(store_path(output, "campaigns", name))
        folders = [
            store_path(output, "suites", s["suite"]) for s in campaign["stages"] if s.get("suite")
        ]
    else:
        try:
            folders = [resolve_suite(output, name)]
        except ValueError:
            folders = [resolve_run(output, name)]
    return [row(*entry) for folder in folders for entry in candidates(folder)]


def summary(stats):
    parts = []
    for key, title in (
        ("capture_s", "capture"),
        ("warmup_s", "warm-up"),
        ("xla_compile_s", "XLA compile"),
    ):
        if key in stats:
            parts.append(f"{title} {stats[key]:.2f}s")
    if "jit_requests" in stats:
        parts.append(f"JIT {stats['jit_hits']}/{stats['jit_requests']} hits")
    if "fixture_cache" in stats:
        parts.append(f"fixture {stats['fixture_cache']}")
    if reservation := stats.get("reservation_gib"):
        peak = stats.get("peak_host_rss_bytes")
        measured = f"{peak / 2**30:.2f}" if peak else "—"
        parts.append(f"peak RSS {measured} / {reservation:.2f} GiB reserved")
    return " · ".join(parts) or "Compilation metrics unavailable"
