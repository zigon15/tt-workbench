"""Compare saved tensors without importing XLA or running the model again."""

import torch

from tt_trace.artifacts import load, step_counts
from tt_trace.checks import worst_quality

from .gradients import GRADIENT_LIMITS, GradientStats, GradientStep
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


def probe_check(row, ref, value, actual, masks):
    site, role = row["tensor"].removeprefix("probe:").rsplit(":", 1)
    row.update(probe=site, module=site.rsplit("#", 1)[0], role=role)
    if "reason" in row:
        return
    row["elements"] = value.numel()
    if role == "output":
        mask = value > 0
        changed = mask != (ref > 0)
        masks[site] = mask, changed
        row["mask_changes"] = int(torch.count_nonzero(changed))
        row["pass"] &= row["mask_changes"] == 0
    if role in ("grad_in", "grad_out"):
        row.update(GradientStats.measure(ref, value).metrics())
    if role == "grad_in":
        mask, changed = masks.get(site, (None, None))
        upstream = actual.get(f"probe:{site}:grad_out")
        if (
            mask is None
            or upstream is None
            or mask.shape != value.shape
            or upstream.shape != value.shape
        ):
            row.update({"pass": False, "reason": "missing or incompatible gate inputs"})
            return
        row["gate_errors"] = int(torch.count_nonzero(value != torch.where(mask, upstream, 0)))
        row["pass"] &= row["gate_errors"] == 0
        squared = (value.double() - ref.double()).square()
        total = float(squared.sum())
        row["mask_error_pct"] = 100 * float(squared[changed].sum()) / total if total else None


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
        if meta.get("probe_relu") != cfg.get("probe_relu"):
            raise ValueError("Incompatible runs: ReLU probes differ")
        reference_id = meta["run_id"]
    eager = read_tensors(run / "inputs/eager.pt")
    rows = []
    gradient_steps = []
    phases = ("forward",) if cfg.get("backward") == "none" else ("forward", "backward")
    for step in range(step_counts(cfg)[2]):
        masks = {}
        for phase in phases:
            path = f"tensors/{step}_{phase}.pt"
            actual = read_tensors(run / path) if (run / path).exists() else {}
            names = [
                key
                for key in eager
                if (
                    key == "y"
                    or key.startswith("bn:")
                    or key.startswith("probe:")
                    and key.endswith((":input", ":output"))
                )
                == (phase == "forward")
            ]
            expected = {key: eager[key] for key in names}
            if reference:
                expected = read_tensors(reference / path) if (reference / path).exists() else {}
            gradients = (
                GradientStep(step, cfg["tolerances"]["atol"]) if phase == "backward" else None
            )
            # FX outputs retain execution order, including repeated calls to one ReLU.
            keys = dict.fromkeys([*actual, *names, *expected])
            normal = sorted(key for key in keys if not key.startswith("probe:"))
            probes = [key for key in keys if key.startswith("probe:")]
            for name in normal + probes:
                ref, value = expected.get(name), actual.get(name)
                row = {
                    "step": step,
                    "phase": phase,
                    "tensor": name,
                    **tensor_error(ref, value, cfg["tolerances"]),
                }
                if name.startswith("bn:") and "reason" not in row:
                    # Every channel in the fixed diagnostic gets the same two examples.
                    # Retain the first value for diagnosis; the gate checks every element.
                    row.update(
                        reference_first=ref.flatten()[0].item(),
                        actual_first=value.flatten()[0].item(),
                    )
                elif name.startswith("probe:"):
                    probe_check(row, ref, value, actual, masks)
                elif gradients is not None:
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
