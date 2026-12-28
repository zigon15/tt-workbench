"""Check the TTIR contraction and overlap order against native CPU BF16 backward."""

import importlib
import subprocess
import sys
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F
from torch.fx.experimental.proxy_tensor import make_fx

from profiler.api import resolve_job
from profiler.campaign import validate
from profiler.patches import read_series
from tt_trace.artifacts import WORKSPACE

ROOT = WORKSPACE / "patches/precision"


def test_combined_controls(tmp_path):
    _, stages = validate(
        WORKSPACE / "benchmarks/campaigns/native-gradient-validation.json", tmp_path
    )
    assert list(stages) == ["standard", "filter", "forward", "ordered"]
    assert not stages["standard"].get("performance_patches")
    base = stages["filter"]["performance_patches"]
    assert base == ["large-filter-gradient"]
    assert stages["filter"]["profiles"] == stages["standard"]["profiles"]
    assert stages["forward"]["performance_patches"] == [*base, "training-forward"]
    assert stages["ordered"]["performance_patches"] == [
        *base,
        "training-forward",
        "ordered-gradients",
        "wide-forward",
    ]
    assert stages["ordered"]["profiles"] == stages["standard"]["profiles"]
    assert stages["forward"]["profiles"] == stages["standard"]["profiles"][:2]
    for key in stages:
        assert stages[key]["workers"] == 1 and stages[key]["adaptive_workers"]
        assert stages[key]["ram_target"] == 80
        for p in stages[key]["profiles"]:
            assert not p["noc"] and p["device_timing"]
            assert p["profiler_program_support_count"] == 8000
            assert p["backward"] == ("native" if p["variant"] == "train" else "none")
    for extension in ("wide-forward", "ordered-gradients"):
        with pytest.raises(ValueError, match="training-forward before"):
            resolve_job(
                {**stages["ordered"], "performance_patches": [extension, "training-forward"]}
            )
    kinds = {}
    _, files = read_series(stages["ordered"], tmp_path, kinds=kinds)
    assert [name for name, kind in kinds.items() if kind == "precision"] == [
        "training-forward",
        "ordered-gradients",
        "wide-forward",
    ]
    for name, data in files.items():
        if name.startswith(("ordered-gradients/", "wide-forward/")):
            assert b"+++ b/test" in data
            subprocess.run(["git", "apply", "--numstat", ROOT / name], cwd=tmp_path, check=True)


@pytest.fixture
def extensions(tmp_path, monkeypatch):
    # Only the pure ATen helpers are needed here. Run the complete TT-XLA
    # and TT-MLIR series on the simulator through the campaign.
    package = ModuleType("candidate_backend")
    package.__path__ = [str(tmp_path / "python_package/tt_torch/backend")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    for name in ("training-forward", "ordered-gradients", "wide-forward"):
        (patch,) = (ROOT / name / "tt-xla").glob("*.patch")
        subprocess.run(
            ["git", "apply", "--exclude=*/backend.py", "--include=python_package/*", patch],
            cwd=tmp_path,
            check=True,
        )
    try:
        yield (
            importlib.import_module("candidate_backend.backward_reductions"),
            importlib.import_module("candidate_backend.wide_forward"),
        )
    finally:
        for name in ("training_forward", "backward_reductions", "wide_forward"):
            sys.modules.pop("candidate_backend." + name, None)


def test_backward_reductions_keep_convolution(extensions):
    module, _ = extensions

    def backward(x, w, dy, fc):
        dx, dw, _ = torch.ops.aten.convolution_backward.default(
            x, x, w, [0], [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, True, False]
        )
        return dx + x, dw, x.float().sum((0, 2, 3)), dy @ fc

    args = [
        torch.ones(*shape).bfloat16()
        for shape in ((2, 32, 8, 8), (32, 32, 3, 3), (2, 1000), (1000, 512))
    ]
    gm = make_fx(backward)(*args)
    module.order_reductions(gm)
    targets = {n.target for n in gm.graph.nodes}
    assert torch.ops.aten.convolution_backward.default in targets
    assert {module._sum_per_channel, module._classifier_input, module.precise_add} <= targets
    torch.testing.assert_close(gm(*args), backward(*args), rtol=0, atol=0)


def test_wide_forward_lowering(extensions):
    _, module = extensions

    def forward(x, w, bias, a, b):
        return F.conv2d(x, w, bias, stride=4, padding=2).relu(), a @ b

    x = (torch.arange(3 * 32 * 32) % 5 - 2).reshape(1, 3, 32, 32).bfloat16()
    w = (torch.arange(64 * 3 * 11 * 11) % 3 - 1).reshape(64, 3, 11, 11).bfloat16()
    args = (x, w, torch.arange(64).bfloat16(), torch.ones(1, 64), torch.ones(64, 32))
    gm = make_fx(forward)(*args)
    module.rewrite_wide_forward(gm)
    assert {module._blocked_conv, module._vector_mm} <= {n.target for n in gm.graph.nodes}
    torch.testing.assert_close(gm(*args), forward(*args), rtol=0, atol=0)


def input_contraction(dy, weight, stride):
    n, out, h, w = dy.shape
    channels, k = weight.shape[1:3]
    # The pinned XLA lowering supplies the reversed kernel for stride one.
    kernel = weight.flip((2, 3)) if stride == 1 else weight
    lhs = dy.transpose(0, 1).reshape(out, n * h * w, 1).float()
    rhs = kernel.reshape(out, 1, -1).float()
    # TT-NN cumsum has an FP32 accumulator. PyTorch CPU cumsum uses double.
    products = lhs * rhs
    acc = products[0]
    for term in products[1:]:
        acc = acc + term
    columns = acc.bfloat16().reshape(n, h * w, channels, k * k)
    columns = columns.permute(3, 0, 1, 2).reshape(k * k * n, h, w, channels)
    if stride == 2:
        columns = F.pad(columns.reshape(-1, h * w, 1, channels), (0, 0, 0, 1))
        columns = F.pad(columns.reshape(k * k * n, h, 1, -1), (0, 0, 0, 1))
        h, w = 2 * h, 2 * w
        columns = columns.reshape(k * k * n, h, w, channels)
    pad = k // 2
    columns = F.pad(columns, (0, 0, pad, pad, pad, pad))
    result = 0
    for tap in range(k * k):
        source = k * k - 1 - tap if stride == 1 else tap
        y, x = k - 1 - tap // k, k - 1 - tap % k
        result = result + columns[source * n : (source + 1) * n, y : y + h, x : x + w]
    return result.permute(0, 3, 1, 2)


def filter_contraction(x, dy, k, stride):
    _, channels, h, w = x.shape
    _, out, oh, ow = dy.shape
    p = (k - 1) // 2
    image = F.pad(x.permute(2, 3, 1, 0), (0, 0, 0, 0, p, p, p, p))
    rows = image.reshape((h + 2 * p) // stride, stride, -1)
    groups = (k + stride - 1) // stride
    bands = torch.cat([rows[i : i + oh] for i in range(groups)], dim=1)[:, :k]
    cols = bands.reshape(oh * k, (w + 2 * p) // stride, -1)
    patches = torch.cat([cols[:, i : i + ow] for i in range(groups)], dim=2)
    packed = patches[:, :, : k * channels * 2].reshape(oh, k, ow, -1).transpose(1, 2)
    a = packed.reshape(oh * ow, -1, 2).permute(2, 1, 0).unsqueeze(2).float()
    b = dy.reshape(2, 1, out, -1).float()
    samples = (a * b).sum(-1)
    result = (samples[0].bfloat16().float() + samples[1]).bfloat16()
    return result.reshape(k, k, channels, out).permute(3, 2, 0, 1)


@pytest.mark.parametrize(
    "h,channels,out,k,stride",
    [
        (64, 3, 64, 7, 2),
        (16, 64, 64, 3, 1),
        (16, 64, 128, 3, 2),
        (16, 64, 128, 1, 2),
        (8, 128, 128, 3, 1),
        (8, 128, 256, 3, 2),
        (4, 256, 512, 1, 2),
        (2, 512, 512, 3, 1),
    ],
)
def test_conv_contracts(h, channels, out, k, stride):
    torch.manual_seed(7)
    x = torch.randn(2, channels, h, h).bfloat16().requires_grad_()
    weight = torch.randn(out, channels, k, k).bfloat16().requires_grad_()
    y = F.conv2d(x, weight, stride=stride, padding=k // 2)
    dy = torch.randn(y.shape).bfloat16()
    y.backward(dy)
    if k <= 3:
        dx = input_contraction(dy, weight.detach(), stride)
        torch.testing.assert_close(dx, x.grad, rtol=0, atol=0)
    if dy.size(2) >= 8:
        dw = filter_contraction(x.detach(), dy, max(k, stride), stride)[:, :, :k, :k]
        torch.testing.assert_close(dw, weight.grad, rtol=0.05, atol=0.125)
        assert (dw.float() - weight.grad.float()).norm() <= 0.04 * weight.grad.float().norm()
