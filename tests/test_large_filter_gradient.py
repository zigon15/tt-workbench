"""Numerical oracle for the TTIR large filter gradient regression."""

import subprocess

import pytest
import torch
import torch.nn.functional as F

from profiler import patches
from profiler.campaign import validate
from profiler.provenance import digest
from tt_trace.artifacts import WORKSPACE, save
from tt_trace.ranking import TOLERANCES


def test_cnn_correctness_preserves_standard_controls(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/cnn-correctness.json", tmp_path)
    assert list(stages) == ["standard"]
    suite = stages["standard"]
    assert not suite.get("performance_patches")
    assert suite["workers"] == 1 and suite["adaptive_workers"] and suite["ram_target"] == 80
    assert not suite["fail_fast"] and len(suite["profiles"]) == 6
    for p in suite["profiles"]:
        assert p["precision"] == "bfloat16" and p["math_fidelity"] == "hifi4" and p["fp32_acc"]
        assert p["steps"] == 1 and not p["warmup"] and p["seed"] == 7
        assert not p["noc"] and p["device_timing"] and not p.get("probe_relu")
        assert p["tt_mode"] == "metadata" and p["profiler_program_support_count"] == 8000
        assert all(p[k] == v for k, v in TOLERANCES["bfloat16"].items())
        if p["variant"] == "train":
            assert p["backward"] == "native" and p["optimization_level"] == 2


def test_large_filter_campaign_preserves_controls(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/large-filter-validation.json", tmp_path)
    assert list(stages) == ["standard"]
    assert not stages["standard"].get("performance_patches")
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


def test_large_filter_archived_for_pinned_replay_only(tmp_path):
    name = "large-filter-gradient"
    relative = f"{name}/tt-mlir/01-large-filter-gradient.patch"
    source = WORKSPACE / "patches/archive/candidates" / relative
    assert digest(source) == "f3386818592f29abb0a775cb6fab97cbc7bde1446a966f189cd8ea9856992d1c"
    assert b"+++ b/test/ttmlir/" in source.read_bytes()
    subprocess.run(["git", "apply", "--numstat", source], cwd=tmp_path, check=True)
    with pytest.raises(ValueError, match="Retired patch set"):
        patches.read_series({"patches": [name]}, tmp_path)
    with pytest.raises(ValueError, match="Retired patch set"):
        patches.import_patch(name, "tt-mlir", source)
    folder = tmp_path / "suites/original"
    target = folder / "patches/candidates" / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(source.read_bytes())
    files = [{"path": relative, "sha256": digest(source)}]
    info = {"sets": [name], "files": files, "sha256": patches.fingerprint(files)}
    provenance = {"performance_patches": info, "patch_categories": {name: "candidate"}}
    save(folder / "suite.json", {"suite_id": "original", "provenance": provenance})
    snap = {"suite": "original", "sha256": info["sha256"]}
    saved, payload = patches.read_series({"patches": [name], "patch_snapshot": snap}, tmp_path)
    assert saved == info and payload == {relative: source.read_bytes()}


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


def test_reduction_shard_regression_uses_standard_classifier(tmp_path):
    _, stages = validate(
        WORKSPACE / "benchmarks/campaigns/reduction-shards-validation.json", tmp_path
    )
    assert list(stages) == ["standard"]
    suite = stages["standard"]
    assert not suite.get("performance_patches") and suite["workers"] == 1
    (p,) = suite["profiles"]
    assert p["experiment"] == "alexnet_classifier" and p["size"] == 4096
    assert p["backward"] == "native" and p["optimization_level"] == 2
    assert p["steps"] == 1 and not p["warmup"] and not p["noc"] and not p["device_timing"]
    assert all(p[key] == value for key, value in TOLERANCES["bfloat16"].items())
