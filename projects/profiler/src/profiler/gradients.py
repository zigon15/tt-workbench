"""Training diagnostics for the saved backward pass, independent of strict checks."""

import math
from dataclasses import dataclass

import torch

from tt_trace.checks import worst_quality

GRADIENT_LIMITS = {
    "pass": {"overall_cosine": 0.999, "tensor_cosine": 0.99, "norm_ratio": [0.95, 1.05]},
    "warning": {"overall_cosine": 0.99, "tensor_cosine": 0.95, "norm_ratio": [0.90, 1.10]},
    "zero_norm": 1e-12,
}


@dataclass
class GradientStats:
    """Sufficient statistics for the concatenation of any number of gradients."""

    ref_squared: float = 0.0
    actual_squared: float = 0.0
    dot: float = 0.0
    opposite: int = 0
    active: int = 0

    @classmethod
    def measure(cls, ref, actual):
        a, b = ref.double().reshape(-1), actual.double().reshape(-1)
        return cls(
            float(a.dot(a)),
            float(b.dot(b)),
            float(a.dot(b)),
            int(torch.count_nonzero((a < 0) & (b > 0)))
            + int(torch.count_nonzero((a > 0) & (b < 0))),
            int(torch.count_nonzero((a != 0) | (b != 0))),
        )

    def add(self, other):
        self.ref_squared += other.ref_squared
        self.actual_squared += other.actual_squared
        self.dot += other.dot
        self.opposite += other.opposite
        self.active += other.active

    def metrics(self):
        ref, actual = math.sqrt(self.ref_squared), math.sqrt(self.actual_squared)
        floor = GRADIENT_LIMITS["zero_norm"]
        cosine = None
        if min(ref, actual) > floor:
            cosine = min(1.0, max(-1.0, self.dot / (ref * actual)))
        return {
            "cosine_similarity": cosine,
            "norm_ratio": actual / ref if ref > floor else None,
            "sign_disagreement_pct": 100 * self.opposite / self.active if self.active else None,
        }

    def grade(self, max_abs, atol, *, overall=False):
        metrics = self.metrics()
        cosine, ratio = metrics["cosine_similarity"], metrics["norm_ratio"]
        if cosine is None:
            if max(self.ref_squared, self.actual_squared) <= GRADIENT_LIMITS["zero_norm"] ** 2:
                return ("pass" if max_abs <= atol else "fail"), "Near-zero norms: absolute error"
            return "fail", "Only one gradient has a near-zero norm"

        def problems(level):
            limits = GRADIENT_LIMITS[level]
            low, high = limits["norm_ratio"]
            issues = []
            if cosine < limits["overall_cosine" if overall else "tensor_cosine"]:
                issues.append("Low cosine similarity")
            if overall and not low <= ratio <= high:
                issues.append("Norm ratio outside range")
            return issues

        if issues := problems("pass"):
            return ("fail" if problems("warning") else "warning"), "; ".join(issues)
        return "pass", None


class GradientStep:
    def __init__(self, step, atol):
        self.step = step
        self.atol = atol
        self.total = GradientStats()
        self.parameters = []
        self.error = None

    def record(self, row, ref, actual):
        if "reason" in row:
            self.error = self.error or f"{row['tensor']}: {row['reason']}"
            row["gradient_quality"] = "fail"
            return
        stats = GradientStats.measure(ref, actual)
        row.update(stats.metrics())
        if row["tensor"] == "x.grad" or not row["tensor"].endswith(".grad"):
            return
        self.parameters.append(row)
        self.total.add(stats)
        status, reason = stats.grade(row["max_abs"], self.atol)
        row["gradient_quality"] = status
        if reason:
            row["gradient_reason"] = reason

    def summary(self):
        result = {"step": self.step, "parameter_tensors": len(self.parameters)}
        if self.error:
            return {**result, "training_quality": "fail", "reason": self.error}
        if not self.parameters:
            return {**result, "training_quality": None, "reason": "No parameter gradients"}
        worst = min(
            (row for row in self.parameters if row["cosine_similarity"] is not None),
            key=lambda row: row["cosine_similarity"],
            default={},
        )
        overall, reason = self.total.grade(
            max(row["max_abs"] for row in self.parameters), self.atol, overall=True
        )
        status = worst_quality([overall, *(row["gradient_quality"] for row in self.parameters)])
        if status != overall:
            row = next(r for r in self.parameters if r["gradient_quality"] == status)
            reason = f"{row['tensor']}: {row['gradient_reason']}"
        return {
            **result,
            **self.total.metrics(),
            "worst_tensor": worst.get("tensor"),
            "worst_cosine": worst.get("cosine_similarity"),
            "training_quality": status,
            "reason": reason,
        }
