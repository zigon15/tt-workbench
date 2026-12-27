"""Exercise the two-layer BatchNorm diagnostic entirely on CPU."""

import pytest
import torch

from profiler.api import ProfileRequest, resolve_job, run_profile
from profiler.compare import compare
from profiler.fixtures import fixture_and_reference
from profiler.tensors import read_tensors
from tt_experiments import benchmark_names
from tt_trace.artifacts import load


def test_saved_statistics_and_backward():
    fixture, expected = fixture_and_reference(
        "batchnorm_check", 7, 1, backward="native", precision="bfloat16"
    )
    for name, mean, invstd, variance, running_mean, running_var in (
        ("first", 2, 1, 1, 2, 2),
        ("second", 4, 0.25, 4, 1, 2.75),
    ):
        assert torch.all(fixture[name + ".running_var"] == 1)
        for key, value in (
            ("mean", mean),
            ("invstd", invstd),
            ("implied_variance", variance),
            ("running_mean", running_mean),
            ("running_var", running_var),
        ):
            tensor = expected[f"bn:{name}.{key}"].double()
            torch.testing.assert_close(tensor, torch.full_like(tensor, value), atol=2e-5, rtol=0)
        assert expected[f"bn:{name}.eval"].shape == fixture["x"].shape
        assert torch.all(expected[f"{name}.weight.grad"] == (0.75 if name == "first" else 0.375))
        assert torch.all(expected[f"{name}.bias.grad"] == 1.25)
    assert torch.all(expected["x.grad"][0] == -0.140625)
    assert torch.all(expected["x.grad"][1] == 0.140625)


def test_diagnostic_is_separate_and_bounded():
    assert "batchnorm_check" not in benchmark_names()
    request = {"version": 1, "experiment": "batchnorm_check"}
    for overrides in (
        {"warmup": 1},
        {"steps": 2},
        {"backward": "none"},
        {"probe_relu": "*"},
        {"backend": "ttsim", "frontend": "crank"},
    ):
        with pytest.raises(ValueError):
            resolve_job({**request, **overrides})
    with pytest.raises(ValueError):
        resolve_job({"version": 1, "profiles": [request, {"version": 1, "experiment": "tiny_mlp"}]})


def test_running_variance_is_gated_independently(tmp_path):
    request = ProfileRequest(experiment="batchnorm_check", precision="bfloat16")
    run = run_profile(request, output=tmp_path, allow_dirty=True).path
    meta = load(run / "manifest.json")
    assert meta["status"] == "completed", meta.get("error")
    assert meta["numeric_pass"] and meta["training_quality"] == "pass"
    path = run / "tensors/0_forward.pt"
    values = read_tensors(path)
    values["bn:first.running_var"].mul_(2)
    torch.save(values, path)
    checks = compare(run)
    assert not checks["pass"] and checks["training_quality"] == "pass"
    (failed,) = [row for row in checks["tensors"] if not row["pass"]]
    assert failed["tensor"] == "bn:first.running_var"
    assert (failed["reference_first"], failed["actual_first"]) == (2, 4)
