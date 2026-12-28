"""Numerical oracle for the TTIR large filter gradient regression."""

import subprocess

import torch
import torch.nn.functional as F

from profiler.campaign import validate
from profiler.patches import read_series
from tt_trace.artifacts import WORKSPACE
from tt_trace.ranking import TOLERANCES

LAYOUT = ["sharded-readback", "shard-grid"]


def test_cnn_correctness_isolates_each_candidate(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/cnn-correctness.json", tmp_path)
    expected = {
        "standard": [],
        "layout": LAYOUT,
        "filter": [*LAYOUT, "large-filter-gradient"],
        "shards": [*LAYOUT, "large-filter-gradient", "reduction-shards"],
    }
    assert list(stages) == list(expected)
    controls = stages["standard"]["profiles"]
    assert len(controls) == 6
    assert stages["filter"]["profiles"] == stages["shards"]["profiles"]
    for key, suite in stages.items():
        assert suite.get("performance_patches", []) == expected[key]
        assert suite["workers"] == 1 and suite["adaptive_workers"] and suite["ram_target"] == 80
        assert not suite["fail_fast"]
        profiles = suite["profiles"]
        if key in ("filter", "shards"):
            assert [p for p in profiles if p["backward"] == "native"] == [controls[1], controls[-1]]
        else:
            assert profiles == controls
        for p in profiles:
            assert p["precision"] == "bfloat16" and p["math_fidelity"] == "hifi4" and p["fp32_acc"]
            assert p["steps"] == 1 and not p["warmup"] and p["seed"] == 7
            assert not p["noc"] and p["device_timing"] and not p.get("probe_relu")
            assert p["tt_mode"] == "metadata" and p["profiler_program_support_count"] == 8000
            assert all(p[k] == v for k, v in TOLERANCES["bfloat16"].items())
            if p["variant"] == "train":
                assert p["backward"] == "native" and p["optimization_level"] == 2


def test_large_filter_campaign_preserves_controls(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/large-filter-validation.json", tmp_path)
    assert list(stages) == ["standard", "layout", "filter"]
    assert not stages["standard"].get("performance_patches")
    assert stages["layout"]["performance_patches"] == LAYOUT
    assert stages["filter"]["performance_patches"] == [*LAYOUT, "large-filter-gradient"]
    for suite in stages.values():
        assert suite["workers"] == 1 and not suite["fail_fast"]
        assert suite["profiles"] == stages["standard"]["profiles"]
        assert [(p["experiment"], p["size"], p["backward"]) for p in suite["profiles"]] == [
            ("resnet18", 32, "none"),
            ("resnet18", 64, "native"),
            ("alexnet", 224, "none"),
            ("alexnet", 224, "native"),
        ]
        for p in suite["profiles"]:
            assert p["precision"] == "bfloat16" and p["seed"] == 7
            assert p["noc"] and p["device_timing"] and not p.get("probe_relu")
            assert all(p[key] == value for key, value in TOLERANCES["bfloat16"].items())
            if p["backward"] == "native":
                assert p["profiler_program_support_count"] == 16000
    _, files = read_series(stages["filter"], tmp_path)
    (path,) = [p for p in files if p.startswith("large-filter-gradient/tt-mlir/")]
    assert b"+++ b/test/ttmlir/" in files[path]
    subprocess.run(
        ["git", "apply", "--numstat", WORKSPACE / "patches/candidates" / path],
        cwd=tmp_path,
        check=True,
    )


def test_large_filter_window_order_and_contraction():
    # Use higher precision to expose indexing errors independently of device
    # rounding. The companion FileCheck covers the BF16 compiler rewrite.
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(1, 3, 224, 224, generator=generator, dtype=torch.float64)
    weight = torch.zeros(64, 3, 11, 11, dtype=x.dtype, requires_grad=True)
    y = F.conv2d(x, weight, stride=4, padding=2)
    dy = torch.randn(y.shape, generator=generator, dtype=x.dtype)
    (expected,) = torch.autograd.grad(y, weight, dy)

    # Build the two overlapping groups of slices in the same HWNC order
    # that PyTorch/XLA's filter gradient supplies to TTIR.
    image = x.permute(2, 3, 1, 0).reshape(224, 672)
    rows = F.pad(image, (6, 6, 2, 2)).reshape(57, 4, 684)
    strips = torch.cat([rows[:55], rows[1:56], rows[2:57, :3]], dim=1)
    cols = strips.reshape(605, 57, 12)
    packed = torch.cat([cols[:, :55], cols[:, 1:56], cols[:, 2:57, :9]], dim=2)
    patches = packed.reshape(55, 11, 55, 33).permute(0, 2, 1, 3).reshape(3025, 363)
    windows = F.unfold(x, 11, padding=2, stride=4).reshape(3, 11, 11, 3025)
    torch.testing.assert_close(
        patches, windows.permute(3, 1, 2, 0).reshape(3025, 363), atol=0, rtol=0
    )
    result = (dy.reshape(64, 3025) @ patches).T.reshape(11, 11, 3, 64)
    torch.testing.assert_close(result.permute(3, 2, 0, 1), expected, atol=1e-11, rtol=1e-11)


def test_reduction_shard_controls(tmp_path):
    _, stages = validate(
        WORKSPACE / "benchmarks/campaigns/reduction-shards-validation.json", tmp_path
    )
    assert list(stages) == ["standard", "filter", "shards"]
    assert not stages["standard"].get("performance_patches")
    base = [*LAYOUT, "large-filter-gradient"]
    assert stages["filter"]["performance_patches"] == base
    assert stages["shards"]["performance_patches"] == [*base, "reduction-shards"]
    for suite in stages.values():
        assert suite["workers"] == 1 and suite["adaptive_workers"] and suite["ram_target"] == 80
        assert suite["profiles"] == stages["standard"]["profiles"]
        for p in suite["profiles"]:
            assert not p["noc"] and p["device_timing"]
            assert p["profiler_program_support_count"] == 8000
            assert p["backward"] == ("native" if p["variant"] == "train" else "none")
    _, files = read_series(stages["shards"], tmp_path)
    prefix = "reduction-shards/tt-metal/"
    paths = [p for p in files if p.startswith(prefix)]
    assert paths == [
        prefix + "01-reduce-height-shards.patch",
        prefix + "02-preserve-vector-padding.patch",
        prefix + "03-test-small-grids.patch",
    ]
    for path in paths:
        assert b"+++ b/tests/ttnn/" in files[path]
        subprocess.run(
            ["git", "apply", "--numstat", WORKSPACE / "patches/candidates" / path],
            cwd=tmp_path,
            check=True,
        )
