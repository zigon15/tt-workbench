"""Read saved checks and select whole passes without loading tensors or PyTorch."""

from .artifacts import load

FAILURE_COUNTS = ("new", "resolved", "persistent", "worsened", "unchanged")


def read_failure_comparisons(path, meta):
    """Read optional tt-profile compare reports without loading tensor data."""
    comparisons = {}
    if not meta.get("eager_sha256"):
        return comparisons
    for file in sorted((path / "reports").glob("against-*.json")):
        try:
            report = load(file)
        except (OSError, ValueError):
            continue
        if (
            not isinstance(report, dict)
            or report.get("candidate") != meta.get("run_id")
            or report.get("cpu_reference_sha256") != meta["eager_sha256"]
            or report.get("tolerances") != meta.get("tolerances")
            or not isinstance(report.get("reference"), str)
            or not isinstance(report.get("tensors"), list)
        ):
            continue
        changes = {}
        for row in report["tensors"]:
            if not isinstance(row, dict) or not isinstance(row.get("cpu_failures"), dict):
                continue
            key = (row.get("step"), row.get("phase"), row.get("tensor"))
            counts = row["cpu_failures"]
            if (
                isinstance(key[0], int)
                and key[1] in ("forward", "backward")
                and isinstance(key[2], str)
                and all(type(counts.get(k)) is int and counts[k] >= 0 for k in FAILURE_COUNTS)
            ):
                changes[key] = counts
        if changes:
            comparisons[report["reference"]] = changes
    return comparisons


def worst_quality(statuses):
    levels = (None, "pass", "warning", "fail")
    return max(statuses, key=levels.index, default=None)


def read_checks(path):
    file = path / "reports/comparison.json"
    return load(file) if file.is_file() else {}


def select_checks(comparison, passes=None, *, reference=None, changes=None):
    """A layer or operation selection includes its whole (step, phase) checks."""
    rows = comparison.get("tensors", [])
    steps = comparison.get("gradient_steps", [])
    if passes is not None:
        rows = [
            row
            for row in rows
            if (row["step"], row.get("phase")) in passes
            or ("phase" not in row and any(row["step"] == s for s, _ in passes))
        ]
        steps = [row for row in steps if (row["step"], "backward") in passes]
    if changes and reference:
        annotated = []
        for row in rows:
            key = (row["step"], row.get("phase"), row["tensor"])
            counts = changes.get(key, {})
            annotated.append(
                {
                    **row,
                    "cpu_failure_reference": reference,
                    **{f"cpu_{k}": counts[k] for k in FAILURE_COUNTS if k in counts},
                }
            )
        rows = annotated
    return {
        "checks": rows,
        "gradient_steps": steps,
        "training_quality": worst_quality(row["training_quality"] for row in steps),
        "gradient_limits": comparison.get("gradient_limits"),
    }
