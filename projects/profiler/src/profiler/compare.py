"""Compare saved tensors without importing XLA or running the model again."""

import torch

from tt_trace.artifacts import load, step_counts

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
        "max_abs": float(diff.abs().max()),
        "relative_l2": relative,
        "pass": close and relative <= limits["relative_l2"],
    }


def compare(run, reference=None):
    cfg = load(run / "manifest.json")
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
    phases = ("forward",) if cfg.get("backward") == "none" else ("forward", "backward")
    for step in range(step_counts(cfg)[2]):
        for phase in phases:
            path = f"tensors/{step}_{phase}.pt"
            actual = read_tensors(run / path) if (run / path).exists() else {}
            names = {k for k in eager if (k == "y") == (phase == "forward")}
            expected = {key: eager[key] for key in names}
            if reference:
                expected = read_tensors(reference / path) if (reference / path).exists() else {}
            for name in sorted(names | actual.keys() | expected.keys()):
                rows.append(
                    {
                        "step": step,
                        "phase": phase,
                        "tensor": name,
                        **tensor_error(expected.get(name), actual.get(name), cfg["tolerances"]),
                    }
                )
    return {
        "reference": reference_id,
        "candidate": cfg["run_id"],
        "tolerances": cfg["tolerances"],
        "pass": all(r["pass"] for r in rows),
        "tensors": rows,
    }


def comparison_table(result):
    lines = [
        f"Reference: `{result['reference']}`. Candidate: `{result['candidate']}`.",
        f"Limits: `{result['tolerances']}`.",
        "",
        "| Step | Tensor | Shape | Finite | Max abs | Relative L2 | Result |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in result["tensors"]:
        status = "Pass" if row["pass"] else row.get("reason", "Outside tolerance")
        values = [f"{row[key]:.5g}" if key in row else "—" for key in ("max_abs", "relative_l2")]
        lines.append(
            f"| {row['step']} | {row['tensor']} | {row.get('shape', '—')} | "
            f"{row.get('finite', '—')} | {values[0]} | {values[1]} | {status} |"
        )
    return "\n".join(lines)
