"""Numerical oracle for the explicit narrowing protected by bf16-roundtrip."""

import pytest
import torch

from profiler.api import resolve_job
from tt_experiments import benchmark_names, make_model


def test_roundtrip_carries_rounding_into_backward():
    model = make_model("bf16_roundtrip", 32).bfloat16()
    # Ties above 1 round to an even mantissa. The same steps below 1 are exact.
    x = torch.tensor([[-3, -2, -1, 0, 1, 2, 3, 4]], dtype=torch.bfloat16).repeat(1, 4)
    expected = torch.tensor([[-3, -2, -1, 0, 0, 2, 4, 4]], dtype=x.dtype).repeat(1, 4)
    x.requires_grad_()
    y = model(x)
    assert torch.equal(y, expected)
    assert not torch.equal(y, x)
    dy = torch.arange(1, 33, dtype=x.dtype).reshape_as(x)
    y.backward(dy)
    assert torch.equal(x.grad, dy)
    assert torch.equal(model.gain.grad, expected * dy)


def test_roundtrip_is_a_standalone_diagnostic(tmp_path):
    assert "bf16_roundtrip" not in benchmark_names()
    profile = {"version": 1, "experiment": "bf16_roundtrip", "backend": "ttsim", "steps": 1}
    suite = {"version": 1, "profiles": [profile]}
    control = resolve_job(suite, tmp_path)
    assert not control.suite.get("performance_patches")
    with pytest.raises(ValueError, match="standard reference fix"):
        resolve_job({**suite, "patches": ["bf16-roundtrip"]}, tmp_path)
    with pytest.raises(ValueError, match="benchmark models"):
        resolve_job(
            {**suite, "profiles": [profile, {**profile, "experiment": "tiny_mlp"}]}, tmp_path
        )
