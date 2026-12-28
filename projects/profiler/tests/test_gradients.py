"""The training diagnostic and strict numerical checks have independent outcomes."""

import json
import math

import pytest
import torch

from profiler.compare import (
    compare,
    comparison_table,
    failure_changes,
    refresh_cosines,
    tensor_error,
)
from profiler.config import TOLERANCES
from profiler.gradients import GradientStats
from profiler.tensors import fingerprint, read_tensors
from tt_trace.artifacts import load, save
from tt_trace.checks import cosine_summary


def capture(path, ref, steps, *, backward="native"):
    (path / "inputs").mkdir(parents=True)
    (path / "tensors").mkdir()
    save(
        path / "manifest.json",
        {
            "run_id": path.name,
            "experiment": "tiny_mlp",
            "fixture_sha256": "abc",
            "steps": len(steps),
            "backward": backward,
            "reference_precision": "bfloat16",
            "tolerances": TOLERANCES["bfloat16"],
        },
    )
    forward = {"y": torch.ones(1, dtype=torch.bfloat16)}
    torch.save({**forward, **ref}, path / "inputs/eager.pt")
    for index, actual in enumerate(steps):
        torch.save(forward, path / f"tensors/{index}_forward.pt")
        if actual is not None:
            torch.save(actual, path / f"tensors/{index}_backward.pt")
    return path


@pytest.mark.parametrize("backward", ["none", "native"])
def test_forward_cosines_and_saved_checks(tmp_path, backward):
    ref = torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16)
    run = capture(tmp_path, {"y": ref}, [{}, {}], backward=backward)
    torch.save({"y": ref}, run / "tensors/0_forward.pt")
    torch.save({"y": torch.tensor([[1.0, 0.0]])}, run / "tensors/1_forward.pt")
    cfg = load(run / "manifest.json")
    cfg.update(status="completed", eager_sha256=fingerprint(read_tensors(run / "inputs/eager.pt")))
    save(run / "manifest.json", cfg)
    result = compare(run)
    rows = result["tensors"]
    assert [r["cosine_similarity"] for r in rows] == [1.0, 0.6]
    assert rows[0]["pass"] and not rows[1]["pass"]
    assert cosine_summary(cfg, result)["min_output_cosine"] == 0.6
    assert all("gradient_quality" not in r for r in rows)
    for row in rows:
        del row["cosine_similarity"]
    assert cosine_summary(cfg, result)["min_output_cosine"] is None
    (run / "reports").mkdir()
    with pytest.raises(ValueError, match="CPU reference"):
        refresh_cosines(run, {**cfg, "eager_sha256": "changed"}, result)
    refresh_cosines(run, cfg, result)
    assert load(run / "reports/comparison.json") == compare(run)
    assert load(run / "manifest.json") == cfg


@pytest.mark.parametrize("value", [None, [], [0, 0], [1e-14, 0], [float("inf"), 1], [1]])
def test_unavailable_output_cosine_does_not_change_strict_checks(value):
    ref = torch.ones(2)
    actual = torch.tensor(value) if value is not None else None
    limits = TOLERANCES["bfloat16"]
    row = tensor_error(ref, actual, limits, forward=True)
    assert row.pop("cosine_similarity") is None
    assert row == tensor_error(ref, actual, limits)


def test_concatenated_parameter_gradients_and_worst_step(tmp_path):
    ref = {
        "x.grad": torch.tensor([500.0]),
        "a.grad": torch.tensor([100.0, 0.0]),
        "b.grad": torch.tensor([1.0, -1.0, 0.0]),
    }
    steps = [
        {**ref, "x.grad": -ref["x.grad"]},
        {**ref, "b.grad": torch.tensor([-1.0, -1.0, 2.0])},
        ref,
    ]
    result = compare(capture(tmp_path, ref, steps))
    assert not result["pass"]
    assert result["training_quality"] == "fail"
    first, bad, last = result["gradient_steps"]
    assert first["training_quality"] == last["training_quality"] == "pass"
    assert first["parameter_tensors"] == 2
    assert first["cosine_similarity"] == pytest.approx(1)
    assert bad["cosine_similarity"] == pytest.approx(10000 / math.sqrt(10002 * 10006))
    assert bad["norm_ratio"] == pytest.approx(math.sqrt(10006 / 10002))
    assert bad["sign_disagreement_pct"] == 25  # One opposite sign, four active positions.
    assert bad["worst_tensor"] == "b.grad" and bad["worst_cosine"] == 0
    assert bad["training_quality"] == "fail"
    assert "b.grad" in bad["reason"]
    tensor = next(r for r in result["tensors"] if r["step"] == 1 and r["tensor"] == "b.grad")
    assert tensor["gradient_quality"] == "fail"
    assert tensor["sign_disagreement_pct"] == pytest.approx(100 / 3)
    x = next(r for r in result["tensors"] if r["tensor"] == "x.grad")
    assert x["cosine_similarity"] == -1 and "gradient_quality" not in x
    assert "Training quality (provisional): **fail**" in comparison_table(result)


@pytest.mark.parametrize(
    "overall,cosine,ratio,expected",
    [
        (True, 0.999, 1.05, "pass"),
        (True, 1, 0.95, "pass"),
        (True, 0.99, 0.90, "warning"),
        (True, 1, 1.10, "warning"),
        (True, 0.989, 1, "fail"),
        (True, 1, 1.101, "fail"),
        (True, 1, 0.899, "fail"),
        (False, 0.99, 2, "pass"),
        (False, 0.95, 1, "warning"),
        (False, 0.949, 1, "fail"),
    ],
)
def test_grade_boundaries(overall, cosine, ratio, expected):
    stats = GradientStats(ref_squared=1, actual_squared=ratio**2, dot=cosine * ratio)
    assert stats.grade(1, 0.125, overall=overall)[0] == expected


def test_independent_status_and_explicit_reference(tmp_path):
    ref = {"w.grad": torch.tensor([1.0, 0.0])}
    candidate = {"w.grad": torch.tensor([1.0, 0.042])}
    run = capture(tmp_path / "new", ref, [candidate])
    strict = compare(run)
    assert not strict["pass"] and strict["training_quality"] == "pass"
    other = capture(tmp_path / "old", ref, [{"w.grad": candidate["w.grad"] / 2}])
    step = compare(run, other)["gradient_steps"][0]
    assert step["cosine_similarity"] == pytest.approx(1.0)
    assert step["norm_ratio"] == 2
    assert step["training_quality"] == "fail"
    assert "ratio" in step["reason"]


def paired_capture(path, values):
    cpu = {"x.grad": torch.zeros(7)}
    run = capture(path, cpu, [{"x.grad": torch.tensor(values, dtype=torch.float32)}])
    meta = load(run / "manifest.json")
    meta.update(
        precision="bfloat16",
        model_sha256="same",
        eager_sha256=fingerprint(read_tensors(run / "inputs/eager.pt")),
    )
    save(run / "manifest.json", meta)
    return run


def test_elementwise_changes_are_separate_from_pair_and_cpu_gates(tmp_path):
    old = paired_capture(tmp_path / "old", [0, 1, 1, 1, 1, 1, 0])
    new = paired_capture(tmp_path / "new", [1, 0, 1, 2, 0.5, -1, 0.125])
    result = compare(new, old)
    assert not result["pass"]
    row = result["tensors"][-1]
    assert row["cpu_failures"] == {
        "new": 1,
        "resolved": 1,
        "persistent": 4,
        "worsened": 1,
        "unchanged": 1,
    }
    assert "| 0 | x.grad | 1 | 1 | 4 | 1 | 1 |" in comparison_table(result)
    assert compare(old, old)["pass"]
    assert not compare(old)["pass"]
    assert "cpu_failures" not in compare(old)["tensors"][-1]
    # The relative L2 gate can fail even when every element is close.
    small = paired_capture(tmp_path / "small", [0.125] * 7)
    assert not compare(small)["pass"]
    assert compare(small, old)["tensors"][-1]["cpu_failures"]["new"] == 0


@pytest.mark.parametrize(
    "key", ["model_sha256", "eager_sha256", "tolerances", "precision", "backward"]
)
def test_incompatible_cpu_evidence_does_not_hide_pair_results(tmp_path, key):
    old = paired_capture(tmp_path / "old", [1] * 7)
    new = paired_capture(tmp_path / "new", [1] * 7)
    file = old / "manifest.json"
    save(file, {**load(file), key: "different"})
    result = compare(new, old)
    assert result["pass"] and key in result["cpu_comparison_unavailable"]
    assert all("cpu_failures" not in row for row in result["tensors"])


def test_missing_or_changed_evidence_never_reports_zero_failures(tmp_path):
    old = paired_capture(tmp_path / "old", [1] * 7)
    new = paired_capture(tmp_path / "new", [1] * 7)
    (old / "tensors/0_backward.pt").unlink()
    result = compare(new, old)
    assert not result["pass"] and "cpu_failures" not in result["tensors"][-1]
    assert "| 0 | x.grad | — | — | — | — | — |" in comparison_table(result)
    torch.save({"y": torch.zeros(1)}, old / "inputs/eager.pt")
    assert "changed" in compare(new, old)["cpu_comparison_unavailable"]


def test_cpu_position_thresholds_and_chunk_boundaries():
    limits = TOLERANCES["bfloat16"]
    cpu = torch.zeros((1 << 20) + 1)
    cpu[0] = 100
    old = cpu.clone()
    new = cpu.clone()
    old[0], new[0] = 106, 105  # Relative tolerance is scaled by the CPU value.
    new[-1] = 1
    assert failure_changes(cpu, old, new, limits) == {
        "new": 1,
        "resolved": 1,
        "persistent": 0,
        "worsened": 0,
        "unchanged": 0,
    }
    assert failure_changes(cpu[:1], old, new, limits) is None
    cpu[-1] = torch.nan
    assert failure_changes(cpu, old, new, limits) is None


@pytest.mark.parametrize(
    "value,reason",
    [
        (None, "missing result"),
        (torch.zeros(2), "shape mismatch"),
        (torch.tensor([float("nan")]), "non-finite tensor"),
        (torch.tensor([float("inf")]), "non-finite tensor"),
    ],
)
def test_invalid_gradients_do_not_produce_partial_scores(tmp_path, value, reason):
    ref = {"w.grad": torch.ones(1), "bias.grad": torch.ones(1)}
    result = compare(capture(tmp_path, ref, [None if value is None else {**ref, "w.grad": value}]))
    json.dumps(result, allow_nan=False)
    assert not result["pass"] and result["training_quality"] == "fail"
    step = result["gradient_steps"][0]
    assert reason in step["reason"] and step.get("cosine_similarity") is None


def test_near_zero_and_inference(tmp_path):
    zero = {"w.grad": torch.zeros(1)}
    result = compare(
        capture(
            tmp_path / "train",
            zero,
            [zero, {"w.grad": torch.tensor([1e-14])}, {"w.grad": torch.ones(1)}],
        )
    )
    json.dumps(result, allow_nan=False)
    empty, tiny, one_sided = result["gradient_steps"]
    assert (
        empty["cosine_similarity"] is empty["norm_ratio"] is empty["sign_disagreement_pct"] is None
    )
    assert tiny["training_quality"] == empty["training_quality"] == "pass"
    assert one_sided["training_quality"] == "fail"
    assert one_sided["cosine_similarity"] is one_sided["norm_ratio"] is None
    inference = compare(capture(tmp_path / "eval", {}, [None], backward="none"))
    assert inference["training_quality"] is None and not inference["gradient_steps"]
    assert "Training quality" not in comparison_table(inference)
