"""Native gradient diagnostics use the parent MLPs and matched compiler settings."""

import pytest
import torch

from profiler.api import resolve_job
from profiler.cli import parser, request_from_args
from profiler.fixtures import fixture_and_reference
from tt_experiments import benchmark_names, make_model
from tt_trace.artifacts import WORKSPACE
from tt_trace.ranking import TOLERANCES

PRESET = WORKSPACE / "benchmarks/presets/transformer-mlp.json"


@pytest.mark.parametrize(
    "experiment,parent,size,path,tokens",
    [
        ("transformer_mlp", "simple_transformer", 64, "block.mlp", 32),
        ("vit_mlp", "vit", 32, "blocks.1.mlp", 64),
    ],
)
def test_seeded_mlp_and_weight_contraction(experiment, parent, size, path, tokens):
    assert experiment not in benchmark_names()
    fixture, expected = fixture_and_reference(
        experiment, 7, 64, backward="native", precision="bfloat16"
    )
    torch.manual_seed(7)
    mlp = make_model(parent, size).get_submodule(path)
    for name, param in mlp.named_parameters():
        assert torch.equal(param, fixture[name])
    mlp.bfloat16()
    x = fixture["x"].bfloat16().requires_grad_()
    assert x.shape == (1, tokens, 64)
    hidden = mlp[0](x)
    hidden.retain_grad()
    y = mlp[2](mlp[1](hidden))
    y.backward(fixture["dy"].bfloat16())
    assert torch.equal(y, expected["y"])
    assert torch.equal(x.grad, expected["x.grad"])
    for name, param in mlp.named_parameters():
        assert torch.equal(param.grad, expected[f"{name}.grad"])
    assert torch.equal(hidden.grad[0].T @ x[0], expected["0.weight.grad"])


def test_mlp_fusion_diagnostic_only_changes_fusion(tmp_path):
    def resolve(*flags):
        args = parser().parse_args(["suite", "--config", str(PRESET), "--no-patches", *flags])
        return resolve_job(request_from_args(args), tmp_path)

    control = resolve()
    explicit = resolve("--no-permute-matmul-fusion")
    assert control.suite == explicit.suite
    assert control.suite["workers"] == 1 and not control.suite.get("performance_patches")
    assert [p.experiment for p in control.profiles] == ["transformer_mlp", "vit_mlp"]
    for base, changed in zip(control.profiles, explicit.profiles, strict=True):
        assert base.optimizations == {
            "optimization_level": 2,
            "math_fidelity": "hifi4",
            "fp32_acc": True,
        }
        assert base.tt_mode == "default" and base.stack == "reference"
        assert base.precision == "bfloat16" and base.backward == "native"
        assert base.tolerances == TOLERANCES["bfloat16"]
        assert base.warmup == 0 and base.steps == 1 and not base.device_timing and not base.noc
        assert changed.preset() == {**base.preset(), "permute_matmul_fusion": False}
