"""Conservative suggestions for retiring older, slower TT-Sim captures."""

import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .artifacts import load, model_path
from .benchmarks import compare_metric, metric


def superseded(output, days=7, keep=()):
    """Yield (store ID, current suite keys, evidence). Never touch partial attempts."""
    if days < 0:
        raise ValueError("Age must be nonnegative")
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=days)
    output = Path(output).resolve()
    protected = set(keep)
    # Linux QSettings NativeFormat. The standalone CLI has no Qt dependency.
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    settings = config / "TT Workbench/Trace Explorer.conf"
    if settings.is_file():
        for line in settings.read_text(errors="replace").splitlines():
            if line.startswith("baseline="):
                protected.add(line.split("=", 1)[1].strip().strip('"'))
    candidates = []
    markers = [*output.glob("*/*/manifest.json"), *output.glob("suites/*/suite.json")]
    for marker in markers:
        root = marker.parent
        if marker.resolve() != marker:
            continue
        state = load(marker)
        if re.search(
            r"(^|[-_ ])(baseline|reference|control)([-_ ]|$)",
            state.get("name") or "",
            re.IGNORECASE,
        ):
            protected.add(root.name)
        suite = marker.name == "suite.json"
        if state.get("baseline"):
            protected.add(state["baseline"])
        if state.get("retry_of"):
            protected.add(state["retry_of"])
        if state.get("status") != "completed" or state.get("source_changed"):
            continue
        if suite:
            if state.get("mixed_revisions") or state.get("suite_id") != root.name:
                continue
            captures = [
                (key, model_path(root, key, job) / "manifest.json")
                for key, job in state["models"].items()
            ]
        else:
            captures = [(None, marker)]
        for key, file in captures:
            if not file.is_file() or file.resolve() != file:
                continue
            meta = load(file)
            options = meta.get("optimizations", {})
            if (
                meta.get("archive")
                or (meta.get("variant") or "").rsplit("--", 1)[-1]
                in ("control", "reference", "baseline")
                or meta.get("backend") != "ttsim"
                or options.get("optimizer_decision_trace")
                or options.get("compiler_perf_metrics")
                or not meta.get("run_id")
                or meta.get("numeric_pass") is not True
                or meta.get("status") != "completed"
                or meta.get("fallbacks") != []
                or meta.get("source_changed")
                or not meta.get("fixture_sha256")
                or not meta.get("model_sha256")
                or (meta.get("backward") != "none" and meta.get("training_quality") != "pass")
                or not metric(meta, "step", "span_cycles").get("median")
            ):
                continue
            try:
                date = datetime.fromisoformat(meta["provenance"]["started_at"])
            except (KeyError, ValueError, TypeError):
                continue
            if date.tzinfo and date <= now:
                candidates.append((date, root.name, key, meta))

    # Newest first: a winner must itself retain its full trace. Do not
    # substitute a patched build for an unpatched baseline or change fidelity.
    retained = []
    groups = {}
    for date, name, key, meta in sorted(candidates, key=lambda c: c[0], reverse=True):
        winner = None
        if date <= cutoff and name not in protected and meta.get("run_id") not in protected:
            for newer, other in retained:
                if newer <= date:
                    continue
                if any(
                    meta.get("optimizations", {}).get(k) != other.get("optimizations", {}).get(k)
                    for k in ("math_fidelity", "fp32_acc", "nhwc_input")
                ):
                    continue
                if bool(meta["provenance"].get("performance_patches")) != bool(
                    other["provenance"].get("performance_patches")
                ):
                    continue
                diff = compare_metric(meta, other, "step", "span_cycles", 5)
                if (
                    not diff["warnings"]
                    and diff["change_pct"] is not None
                    and diff["change_pct"] <= -5
                ):
                    winner = (
                        f"{meta['run_id']} → {other['run_id']} ({diff['change_pct']:.1f}% span)"
                    )
                    break
        if winner:
            groups.setdefault(name, []).append((key, winner))
        else:
            retained.append((date, meta))
    for name, items in groups.items():
        yield name, tuple(k for k, _ in items if k is not None), [msg for _, msg in items]
