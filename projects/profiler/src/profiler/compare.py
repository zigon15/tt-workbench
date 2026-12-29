"""Compare saved tensors without importing XLA or running the model again."""

import torch

from tt_trace.artifacts import load, save, step_counts
from tt_trace.checks import FAILURE_COUNTS, worst_quality

from .gradients import GRADIENT_LIMITS, GradientStats, GradientStep
from .tensors import fingerprint, read_tensors

PROBE_PREFIXES = ("probe:", "batchnorm:")


def model_tensors(values):
    return {k: v for k, v in values.items() if not k.startswith(PROBE_PREFIXES)}


def cpu_reference_issue(cfg, reference, meta, eager, *, model_only=False):
    """Keep direct comparisons available even when CPU attribution is unsafe."""
    for key in (
        "model_sha256",
        "fixture_sha256",
        "eager_sha256",
        "reference_precision",
        "precision",
        "tolerances",
        "backward",
    ):
        if key == "eager_sha256" and model_only:
            continue
        if not cfg.get(key) or meta.get(key) != cfg[key]:
            return f"missing or different {key}"
    if step_counts(cfg) != step_counts(meta):
        return "warm-up or measured steps differ"
    if fingerprint(eager) != cfg.get("eager_sha256"):
        return "candidate CPU tensors changed"
    path = reference / "inputs/eager.pt"
    control = read_tensors(path) if path.is_file() else {}
    if not control or fingerprint(control) != meta.get("eager_sha256"):
        return "control CPU tensors missing or changed"
    if model_only and fingerprint(model_tensors(control)) != fingerprint(model_tensors(eager)):
        return "CPU model tensors differ"
    return None


def failure_changes(cpu, control, candidate, limits):
    """Classify positions against the same CPU values, independently of relative L2."""
    if cpu is None or cpu.shape != candidate.shape or not torch.isfinite(cpu).all():
        return None
    counts = dict.fromkeys(FAILURE_COUNTS, 0)
    # Bound temporary masks and double-precision buffers on large training tensors.
    parts = (t.reshape(-1).split(1 << 20) for t in (cpu, control, candidate))
    for expected, before, after in zip(*parts, strict=True):
        expected, before, after = expected.double(), before.double(), after.double()
        old = ~torch.isclose(before, expected, atol=limits["atol"], rtol=limits["rtol"])
        new = ~torch.isclose(after, expected, atol=limits["atol"], rtol=limits["rtol"])
        both = old & new
        counts["new"] += int((new & ~old).sum())
        counts["resolved"] += int((old & ~new).sum())
        counts["persistent"] += int(both.sum())
        counts["worsened"] += int(
            (both & ((after - expected).abs() > (before - expected).abs())).sum()
        )
        counts["unchanged"] += int((both & (after == before)).sum())
    return counts


def tensor_error(expected, actual, limits, *, forward=False):
    error = {"pass": False}
    if forward:
        error["cosine_similarity"] = None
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
    norm = ref.norm()
    relative = float(diff.norm() / norm.clamp_min(1e-12))
    if forward:
        other = value.norm()
        if min(norm, other) > 1e-12:
            dot = ref.reshape(-1).dot(value.reshape(-1))
            error["cosine_similarity"] = float((dot / (norm * other)).clamp(-1, 1))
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


def batchnorm_checks(step, eps, fixture, forward, backward, limits):
    """Check each layer independently using device x and dy, never as the model oracle."""
    for module, epsilon in eps.items():
        prefix = f"batchnorm:{module}:"
        key = f"{module}." if module else ""
        x = forward.get(prefix + "input")
        dy = backward.get(prefix + "grad_out")
        if x is None or dy is None or x.shape != dy.shape:
            yield {
                "step": step,
                "phase": "backward",
                "tensor": f"local:{module}:input",
                "probe": module or "<root>",
                "module": module,
                "role": "input",
                "pass": False,
                "reason": "missing or incompatible local BatchNorm inputs",
            }
            continue
        weight = fixture[key + "weight"].to(x.dtype)
        bias = fixture[key + "bias"].to(x.dtype)
        y, mean, invstd = torch.ops.aten.native_batch_norm.default(
            x, weight, bias, None, None, True, 0.1, epsilon
        )
        dx, dw, db = torch.ops.aten.native_batch_norm_backward.default(
            dy, x, weight, None, None, mean, invstd, True, epsilon, [True, True, True]
        )
        for role, ref, value in (
            ("output", y, forward.get(prefix + "output")),
            ("grad_in", dx, backward.get(prefix + "grad_in")),
            ("weight_gradient", dw, backward.get(key + "weight.grad")),
            ("bias_gradient", db, backward.get(key + "bias.grad")),
        ):
            row = tensor_error(ref, value, limits, forward=role == "output")
            if role != "output" and "reason" not in row:
                row.update(GradientStats.measure(ref, value).metrics())
            yield {
                **row,
                "step": step,
                "phase": "forward" if role == "output" else "backward",
                "tensor": f"local:{module}:{role}",
                "probe": module or "<root>",
                "module": module,
                "role": role,
                "local_reference": True,
            }


def compare(run, reference=None, *, model_only=False):
    if model_only and not reference:
        raise ValueError("Model-only comparisons require two captures")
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
        if not model_only and meta.get("probe_relu") != cfg.get("probe_relu"):
            raise ValueError("Incompatible runs: ReLU probes differ")
        if not model_only and meta.get("probe_batchnorm") != cfg.get("probe_batchnorm"):
            raise ValueError("Incompatible runs: BatchNorm probes differ")
        reference_id = meta["run_id"]
    eager = read_tensors(run / "inputs/eager.pt")
    attribution = {}
    if reference:
        issue = cpu_reference_issue(cfg, reference, meta, eager, model_only=model_only)
        if issue:
            attribution["cpu_comparison_unavailable"] = issue
        else:
            attribution["cpu_reference_sha256"] = (
                fingerprint(model_tensors(eager)) if model_only else cfg["eager_sha256"]
            )
    if model_only:
        eager = model_tensors(eager)
        attribution["model_only"] = True
    local = cfg.get("probe_batchnorm") and not reference
    if local:
        fixture = read_tensors(run / "inputs/fixture.pt")
        if fingerprint(fixture) != cfg["fixture_sha256"]:
            raise ValueError("BatchNorm probe fixture changed")
        path = run / "graphs/batchnorm.json"
        eps = load(path) if path.is_file() else {}
        selected = {
            key.removeprefix("batchnorm:").removesuffix(":input")
            for key in eager
            if key.startswith("batchnorm:") and key.endswith(":input")
        }
        if not selected or eps.keys() != selected:
            raise ValueError("Missing or mismatched BatchNorm probe metadata")
    rows = []
    gradient_steps = []
    phases = ("forward",) if cfg.get("backward") == "none" else ("forward", "backward")
    for step in range(step_counts(cfg)[2]):
        masks = {}
        for phase in phases:
            path = f"tensors/{step}_{phase}.pt"
            actual = read_tensors(run / path) if (run / path).exists() else {}
            if local and phase == "forward":
                forward = actual
            names = [
                key
                for key in eager
                if (
                    key == "y"
                    or key.startswith("bn:")
                    or key.startswith(PROBE_PREFIXES)
                    and key.endswith((":input", ":output"))
                )
                == (phase == "forward")
            ]
            expected = {key: eager[key] for key in names}
            if reference:
                expected = read_tensors(reference / path) if (reference / path).exists() else {}
            if model_only:
                actual, expected = model_tensors(actual), model_tensors(expected)
            gradients = (
                GradientStep(step, cfg["tolerances"]["atol"]) if phase == "backward" else None
            )
            # FX outputs retain execution order, including repeated calls to one ReLU.
            keys = dict.fromkeys([*actual, *names, *expected])
            normal = sorted(key for key in keys if not key.startswith(PROBE_PREFIXES))
            probes = [key for key in keys if key.startswith(PROBE_PREFIXES)]
            for name in normal + probes:
                ref, value = expected.get(name), actual.get(name)
                row = {
                    "step": step,
                    "phase": phase,
                    "tensor": name,
                    **tensor_error(ref, value, cfg["tolerances"], forward=phase == "forward"),
                }
                if "cpu_reference_sha256" in attribution and "reason" not in row:
                    changes = failure_changes(eager.get(name), ref, value, cfg["tolerances"])
                    if changes is not None:
                        row["cpu_failures"] = changes
                if name.startswith("bn:") and "reason" not in row:
                    # Every channel in the fixed diagnostic gets the same two examples.
                    # Retain the first value for diagnosis; the gate checks every element.
                    row.update(
                        reference_first=ref.flatten()[0].item(),
                        actual_first=value.flatten()[0].item(),
                    )
                elif name.startswith("probe:"):
                    probe_check(row, ref, value, actual, masks)
                elif name.startswith("batchnorm:"):
                    module, role = name.removeprefix("batchnorm:").rsplit(":", 1)
                    row.update(probe=module or "<root>", module=module, role=role)
                    if phase == "backward" and "reason" not in row:
                        row.update(GradientStats.measure(ref, value).metrics())
                elif gradients is not None:
                    gradients.record(row, ref, value)
                rows.append(row)
            if gradients is not None:
                gradient_steps.append(gradients.summary())
                if local:
                    rows.extend(
                        batchnorm_checks(step, eps, fixture, forward, actual, cfg["tolerances"])
                    )
    return {
        **attribution,
        "reference": reference_id,
        "candidate": cfg["run_id"],
        "tolerances": cfg["tolerances"],
        "pass": all(r["pass"] for r in rows),
        "tensors": rows,
        "training_quality": worst_quality(row["training_quality"] for row in gradient_steps),
        "gradient_steps": gradient_steps,
        "gradient_limits": GRADIENT_LIMITS if gradient_steps else None,
    }


def refresh_cosines(run, cfg, checks):
    """Add missing forward diagnostics without rewriting a capture or regrading it."""
    rows = [
        row
        for row in checks.get("tensors", [])
        if row.get("phase") == "forward" and "cosine_similarity" not in row
    ]
    if not rows or cfg.get("archive") or cfg.get("status") != "completed":
        return
    eager = read_tensors(run / "inputs/eager.pt")
    if (
        checks.get("candidate") != cfg["run_id"]
        or checks.get("reference") != f"eager_{cfg.get('reference_precision', 'float32')}"
        or checks.get("tolerances") != cfg["tolerances"]
        or fingerprint(eager) != cfg.get("eager_sha256")
    ):
        raise ValueError(f"Cannot verify saved CPU reference for {cfg['run_id']}")
    for step in range(step_counts(cfg)[2]):
        actual = read_tensors(run / f"tensors/{step}_forward.pt")
        for row in rows:
            if row["step"] != step:
                continue
            name = row["tensor"]
            result = tensor_error(
                eager.get(name), actual.get(name), cfg["tolerances"], forward=True
            )
            cosine = result.pop("cosine_similarity")
            if any(row.get(key) != value for key, value in result.items()):
                raise ValueError(f"Saved check differs for {cfg['run_id']} step {step} {name}")
            row["cosine_similarity"] = cosine
    save(run / "reports/comparison.json", checks)


def comparison_table(result):
    def number(row, key):
        if row.get(key) is None:
            return "—"
        return f"{row[key]:.10g}" if key == "cosine_similarity" else f"{row[key]:.6g}"

    lines = [
        f"Reference: `{result['reference']}`. Candidate: `{result['candidate']}`.",
        f"Limits: `{result['tolerances']}`.",
        "",
    ]
    if result.get("model_only"):
        lines.insert(1, "Model tensors only. Probe values are excluded.")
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
    if issue := result.get("cpu_comparison_unavailable"):
        lines += ["", f"CPU failure changes unavailable: {issue}."]
    if "cpu_reference_sha256" in result:
        lines += [
            "",
            "Elementwise failures against the same CPU reference (— = unavailable).",
            "Worsened and unchanged are subsets of persistent failures.",
            "",
            "| Step | Tensor | New | Resolved | Persistent | Worsened | Unchanged |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in result["tensors"]:
            counts = row.get("cpu_failures", {})
            values = " | ".join(str(counts.get(key, "—")) for key in FAILURE_COUNTS)
            lines.append(f"| {row['step']} | {row['tensor']} | {values} |")
    return "\n".join(lines)
