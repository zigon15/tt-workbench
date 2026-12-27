"""Read saved checks and select whole passes without loading tensors or PyTorch."""

from .artifacts import load


def worst_quality(statuses):
    levels = (None, "pass", "warning", "fail")
    return max(statuses, key=levels.index, default=None)


def read_checks(path):
    file = path / "reports/comparison.json"
    return load(file) if file.is_file() else {}


def select_checks(comparison, passes=None):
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
    return {
        "checks": rows,
        "gradient_steps": steps,
        "training_quality": worst_quality(row["training_quality"] for row in steps),
        "gradient_limits": comparison.get("gradient_limits"),
    }
