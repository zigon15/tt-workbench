"""Keep isolated layer checks faithful to the original networks and out of benchmark tiers."""

import pytest
import torch

from profiler.api import resolve_job
from profiler.campaign import validate
from profiler.cli import parser, request_from_args
from profiler.fixtures import fixture_and_reference
from tt_experiments import MODELS, benchmark_names, make_model
from tt_trace.artifacts import WORKSPACE, load
from tt_trace.ranking import TOLERANCES


@pytest.mark.parametrize(
    "name, parent, path, x_shape, y_shape",
    [
        ("resnet18_batchnorm", "resnet18", "layer1.0.bn1", (2, 64, 8, 8), (2, 64, 8, 8)),
        ("resnet18_final_batchnorm", "resnet18", "layer4.1.bn2", (2, 512, 1, 1), (2, 512, 1, 1)),
        ("resnet18_maxpool", "resnet18", "maxpool", (2, 64, 16, 16), (2, 64, 8, 8)),
        ("decoder_upsample", "encoder_decoder_cnn", "decoder.0", (1, 32, 8, 8), (1, 32, 16, 16)),
        ("resnet18_block", "resnet18", "layer1.0", (2, 64, 8, 8), (2, 64, 8, 8)),
        ("resnet18_transition", "resnet18", "layer3.0", (2, 128, 8, 8), (2, 256, 4, 4)),
        ("resnet18_transition_conv", "resnet18", "layer3.0.conv1", (2, 128, 8, 8), (2, 256, 4, 4)),
        (
            "resnet18_projection",
            "resnet18",
            "layer4.0.downsample.0",
            (2, 256, 2, 2),
            (2, 512, 1, 1),
        ),
        ("resnet18_filter", "resnet18", "conv1", (2, 3, 224, 224), (2, 64, 112, 112)),
        ("alexnet_filter", "alexnet", "features.0", (1, 3, 224, 224), (1, 64, 55, 55)),
        ("alexnet_classifier", "alexnet", "classifier.5", (1, 4096), (1, 1000)),
    ],
)
def test_layer_native_gradients(name, parent, path, x_shape, y_shape):
    assert name not in benchmark_names()
    size = MODELS[name].sizes[0]
    fixture, expected = fixture_and_reference(
        name, 7, size, backward="native", precision="bfloat16"
    )
    torch.manual_seed(7)
    layer = make_model(parent, MODELS[parent].sizes[0]).get_submodule(path)
    assert fixture["x"].shape == x_shape
    assert expected["y"].shape == y_shape
    assert expected["x.grad"].shape == x_shape
    assert expected.keys() == {"y", "x.grad"} | {
        f"{key}.grad" for key, _ in layer.named_parameters()
    }
    for key, param in layer.named_parameters():
        assert torch.equal(fixture[key], param)
        assert expected[f"{key}.grad"].shape == param.shape
    assert all(t.dtype == torch.bfloat16 and t.isfinite().all() for t in expected.values())
    x = fixture["x"].bfloat16().requires_grad_()
    output = layer.bfloat16()(x)
    assert torch.equal(output, expected["y"])
    grads = torch.autograd.grad(output, (x, *layer.parameters()), fixture["dy"].bfloat16())
    assert torch.equal(grads[0], expected["x.grad"])
    for (key, _), grad in zip(layer.named_parameters(), grads[1:], strict=True):
        assert torch.equal(grad, expected[f"{key}.grad"])
    if name == "alexnet_classifier":
        assert torch.equal(expected["bias.grad"], fixture["dy"][0].bfloat16())
    if name == "resnet18_maxpool":
        padded = torch.nn.functional.pad(x.detach(), (1, 1, 1, 1), value=-torch.inf)
        windows = padded.unfold(2, 3, 2).unfold(3, 3, 2)
        winners = windows == expected["y"][..., None, None]
        assert (winners.sum((-1, -2)) > 1).any()


def test_input_filters_match_full_training_settings(tmp_path):
    preset = load(WORKSPACE / "benchmarks/presets/aligned-input-filters.json")
    control = resolve_job(preset, tmp_path)
    assert control.suite["workers"] == 1 and not control.suite["fail_fast"]
    assert [p.experiment for p in control.profiles] == ["resnet18_filter", "alexnet_filter"]
    for p in control.profiles:
        assert p.stack == "aligned" and p.tt_mode == "default" and p.backward == "native"
        assert p.precision == "bfloat16" and p.size == 224 and p.seed == 7
        assert p.steps == 1 and not p.warmup and not p.device_timing and not p.noc
        assert p.optimizations == {
            "optimization_level": 1,
            "math_fidelity": "hifi4",
            "fp32_acc": True,
        }
        assert MODELS[p.experiment].policy.serial_training


def test_quick_preset_and_standard_control(tmp_path):
    path = WORKSPACE / "benchmarks/presets/cnn-quick.json"
    control = resolve_job(load(path), tmp_path)
    args = parser().parse_args(["suite", "--config", str(path), "--no-patches"])
    standard = resolve_job(request_from_args(args), tmp_path)
    assert not standard.suite.get("performance_patches")
    assert standard.profiles == control.profiles
    assert control.suite["workers"] == 1
    assert [p.experiment for p in control.profiles] == ["residual_cnn", "resnet18_block"]
    for p in control.profiles:
        assert p.steps == 1 and p.warmup == 0 and p.backward == "native"
        assert p.tt_mode == "default" and not p.device_timing and not p.noc
        assert p.precision == "bfloat16"
        assert p.optimizations == {
            "math_fidelity": "hifi4",
            "fp32_acc": True,
            "optimization_level": 1,
        }
        assert p.tolerances == TOLERANCES["bfloat16"]


def test_shard_timing_matches_standard_levels_without_duplicate_controls(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/shard-costs.json", tmp_path)
    assert list(stages) == ["level1", "level2"]
    control, *level2 = stages["level2"]["profiles"]
    assert control["experiment"] == "tiny_mlp" and control["optimization_level"] == 2
    level1 = stages["level1"]["profiles"]
    assert [p["experiment"] for p in level1] == [
        "residual_cnn",
        "resnet18_transition_conv",
        "alexnet_classifier",
    ]
    assert all(p["optimization_level"] == 1 for p in level1)
    assert level2 == [{**p, "optimization_level": 2} for p in level1]
    for suite in stages.values():
        assert not suite.get("performance_patches")
        assert suite["workers"] == 1
        for p in resolve_job(suite, tmp_path).profiles:
            assert p.backend == "ttsim" and p.tt_mode == "metadata" and p.backward == "native"
            assert p.device_timing and not p.noc and (p.warmup, p.steps) == (1, 3)
            assert p.precision == "bfloat16" and p.tolerances == TOLERANCES["bfloat16"]
            assert p.optimizations["math_fidelity"] == "hifi4" and p.optimizations["fp32_acc"]
            assert not p.probe_relu
