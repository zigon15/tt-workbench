"""Host checks for the optional TT-XLA fusion experiments."""

import pytest
import torch

from profiler import campaign, patches
from tt_trace.artifacts import WORKSPACE


def test_relu_commutes_with_bf16_rounding_for_finite_values():
    # Include both sides of BF16 boundaries, subnormals and signed zero.
    x = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
    x = x[torch.isfinite(x)]
    x = torch.cat([x, x.nextafter(torch.zeros_like(x)), torch.tensor([1.003, -1.003])])
    before = torch.relu(x.bfloat16()).float()
    after = torch.relu(x).bfloat16().float()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert not torch.equal(before, torch.relu(x))


@pytest.mark.parametrize("shape", [(1, 32, 2, 32), (2, 64, 4, 32), (1, 17, 3, 7)])
def test_combined_attention_permutation(shape):
    k = torch.arange(torch.Size(shape).numel()).reshape(shape)
    assert torch.equal(k.permute(0, 2, 3, 1), k.permute(0, 2, 1, 3).transpose(-2, -1))


@pytest.mark.parametrize("name", ["resnet18-fusion", "focus-xla-fusion"])
def test_fusion_campaign_isolation(tmp_path, name):
    _, suites = campaign.validate(WORKSPACE / f"benchmarks/campaigns/{name}.json", tmp_path)
    for prefix in [""] if name == "resnet18-fusion" else ["infer-", "train-"]:
        base, fused, binary = (suites[prefix + key] for key in ("standard", "fusion", "binary"))
        assert not base["performance_patches"]
        assert (
            fused["performance_patches"]
            == binary["performance_patches"]
            == [
                "compiler-controls",
                "matmul-activation",
                "attention-permute",
            ]
        )
        assert base["profiles"] == fused["profiles"]
        assert binary["profiles"] == [
            {**profile, "eltwise_activation_fusion": True} for profile in base["profiles"]
        ]
        assert base["workers"] == fused["workers"] == binary["workers"]
        for p in base["profiles"]:
            assert p["tt_mode"] == "default" and p["optimization_level"] == 1
            assert p["precision"] == "bfloat16" and p["math_fidelity"] == "hifi4" and p["fp32_acc"]


@pytest.mark.parametrize("repo", ["tt-mlir", "tt-metal", "tt-xla"])
def test_fusion_patches_apply_in_order(repo):
    source = patches.UPSTREAM / repo
    if not (source / ".git").is_dir():
        pytest.skip("requires reference TT sources")
    files = [
        path
        for name in ("compiler-controls", "matmul-activation", "attention-permute")
        for path in sorted((patches.PATCHES / name / repo).glob("*.patch"))
    ]
    sha = patches.git(source, "rev-parse", "HEAD")
    assert patches.check_series(source, sha, files) != patches.git(
        source, "rev-parse", "HEAD^{tree}"
    )
