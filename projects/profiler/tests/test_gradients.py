"""The training diagnostic and strict numerical checks have independent outcomes."""

import json
import math

import pytest
import torch

from profiler.compare import compare, comparison_table
from profiler.config import TOLERANCES
from profiler.gradients import GradientStats
from tt_trace.artifacts import save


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
