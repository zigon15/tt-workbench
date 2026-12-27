"""Compare saved tensors without importing XLA or running the model again."""

import torch

from tt_trace.artifacts import load, step_counts
from tt_trace.checks import worst_quality

from .gradients import GRADIENT_LIMITS, GradientStep
from .tensors import read_tensors


def tensor_error(expected, actual, limits):
    error = {"pass": False}
    if expected is None or actual is None:
        return {**error, "reason": "missing reference" if expected is None else "missing result"}
    error.update(
        shape=list(actual.shape),
        reference_shape=list(expected.shape),
        dtype=str(actual.dtype),
        finite=bool(torch.isfinite(actual).all()),
        reference_finite=bool(torch.isfinite(expected).all()),
    )
    if expected.shape != actual.shape:
        return {**error, "reason": "shape mismatch"}
    if not error["finite"] or not error["reference_finite"]:
        return {**error, "reason": "non-finite tensor"}
    ref, value = expected.double(), actual.double()
    diff = value - ref
    relative = float(diff.norm() / ref.norm().clamp_min(1e-12))
    close = torch.allclose(value, ref, rtol=limits["rtol"], atol=limits["atol"])
    return {
        **error,
        "max_abs": float(diff.abs().max()) if diff.numel() else 0.0,
        "relative_l2": relative,
        "pass": close and relative <= limits["relative_l2"],
    }


def compare(run, reference=None):
    cfg = load(run / "manifest.json")
    if cfg.get("archive") or (reference and load(reference / "manifest.json").get("archive")):
        raise ValueError(
            "Archived captures have no raw output tensors. Compare saved results in Trace Explorer."
        )
    # Older captures always saved an FP32 reference, even for BF16 workers.
    reference_id = f"eager_{cfg.get('reference_precision', 'float32')}"
    if reference:
        meta = load(reference / "manifest.json")
        if step_counts(meta)[2] != step_counts(cfg)[2]:
            raise ValueError("Incompatible runs: total steps differ")
        for key in ("experiment", "fixture_sha256"):
            if meta[key] != cfg[key]:
                raise ValueError(f"Incompatible runs: {key} differs")
        reference_id = meta["run_id"]
    eager = read_tensors(run / "inputs/eager.pt")
    rows = []
    gradient_steps = []
    phases = ("forward",) if cfg.get("backward") == "none" else ("forward", "backward")
    for step in range(step_counts(cfg)[2]):
        for phase in phases:
            path = f"tensors/{step}_{phase}.pt"
            actual = read_tensors(run / path) if (run / path).exists() else {}
            names = {k for k in eager if (k == "y") == (phase == "forward")}
            expected = {key: eager[key] for key in names}
            if reference:
                expected = read_tensors(reference / path) if (reference / path).exists() else {}
            gradients = (
                GradientStep(step, cfg["tolerances"]["atol"]) if phase == "backward" else None
            )
            for name in sorted(names | actual.keys() | expected.keys()):
                ref, value = expected.get(name), actual.get(name)
                row = {
                    "step": step,
                    "phase": phase,
                    "tensor": name,
                    **tensor_error(ref, value, cfg["tolerances"]),
                }
                if gradients is not None:
                    gradients.record(row, ref, value)
                rows.append(row)
            if gradients is not None:
                gradient_steps.append(gradients.summary())
    return {
        "reference": reference_id,
        "candidate": cfg["run_id"],
        "tolerances": cfg["tolerances"],
        "pass": all(r["pass"] for r in rows),
        "tensors": rows,
        "training_quality": worst_quality(row["training_quality"] for row in gradient_steps),
        "gradient_steps": gradient_steps,
        "gradient_limits": GRADIENT_LIMITS if gradient_steps else None,
    }


def comparison_table(result):
    def number(row, key):
        return f"{row[key]:.6g}" if row.get(key) is not None else "—"

    lines = [
        f"Reference: `{result['reference']}`. Candidate: `{result['candidate']}`.",
        f"Limits: `{result['tolerances']}`.",
        "",
    ]
    if result.get("gradient_steps"):
        lines += [
            f"Training quality (provisional): **{result['training_quality'] or 'unavailable'}**",
            "",
            "| Step | Parameter cosine | Norm ratio | Opposite signs % | Worst tensor | Min cosine | Quality |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in result["gradient_steps"]:
            lines.append(
                f"| {row['step']} | {number(row, 'cosine_similarity')} | {number(row, 'norm_ratio')} | "
                f"{number(row, 'sign_disagreement_pct')} | {row.get('worst_tensor') or '—'} | "
                f"{number(row, 'worst_cosine')} | {row['training_quality'] or '—'} |"
            )
        lines.append("")
    lines += [
        "| Step | Tensor | Shape | Finite | Max abs | Relative L2 | Result | Cosine | Norm ratio | Opposite signs % | Gradient |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in result["tensors"]:
        status = "Pass" if row["pass"] else row.get("reason", "Outside tolerance")
        lines.append(
            f"| {row['step']} | {row['tensor']} | {row.get('shape', '—')} | "
            f"{row.get('finite', '—')} | {number(row, 'max_abs')} | {number(row, 'relative_l2')} | "
            f"{status} | {number(row, 'cosine_similarity')} | {number(row, 'norm_ratio')} | "
            f"{number(row, 'sign_disagreement_pct')} | {row.get('gradient_quality', '—')} |"
        )
    return "\n".join(lines)
