"""Run the training-only forward rewrite on ATen with the real AOT partition."""

import copy
import runpy
import subprocess

import pytest
import torch
import torch.nn.functional as F
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd

from profiler.campaign import validate
from profiler.patches import read_series
from tt_experiments import MODELS
from tt_trace.artifacts import WORKSPACE
from tt_trace.ranking import TOLERANCES

PATCH = WORKSPACE / "patches/precision/training-forward/tt-xla/01-training-forward.patch"


def test_precision_campaign(tmp_path):
    _, stages = validate(
        WORKSPACE / "benchmarks/campaigns/training-forward-validation.json", tmp_path
    )
    assert list(stages) == ["standard", "layout", "roundtrip", "precise"]
    layout = ["p2-residual-guard", "layout-safety"]
    assert not stages["standard"].get("performance_patches")
    assert stages["layout"]["performance_patches"] == layout
    assert stages["roundtrip"]["performance_patches"] == [*layout, "bf16-roundtrip"]
    assert stages["precise"]["performance_patches"] == [
        *layout,
        "bf16-roundtrip",
        "training-forward",
    ]
    for data in stages.values():
        assert data["adaptive_workers"] and data["ram_target"] == 80 and data["workers"] == 1
        assert data["profiles"] == stages["standard"]["profiles"]
        control, *training = data["profiles"]
        assert control["backward"] == "none" and not control.get("probe_relu")
        assert training[0]["experiment"] == control["experiment"] == "resnet18"
        for p in training:
            assert p["probe_relu"] == "*" and p["backward"] == "native"
            assert p["precision"] == "bfloat16" and p["seed"] == 7
            assert all(p[key] == value for key, value in TOLERANCES["bfloat16"].items())
    kinds = {}
    _, files = read_series(stages["precise"], tmp_path, kinds=kinds)
    assert kinds == {
        **dict.fromkeys([*layout, "bf16-roundtrip"], "candidate"),
        "training-forward": "precision",
    }
    patches = {
        key: content
        for key, content in files.items()
        if key.startswith(("bf16-roundtrip/", "training-forward/"))
    }
    assert set(patches) == {
        "bf16-roundtrip/tt-mlir/01-preserve-bf16-roundtrip.patch",
        "training-forward/tt-xla/01-training-forward.patch",
    }
    for key, content in patches.items():
        assert b"+++ b/test" in content
        section = "precision" if key.startswith("training-forward/") else "candidates"
        subprocess.run(
            ["git", "apply", "--numstat", WORKSPACE / "patches" / section / key],
            cwd=tmp_path,
            check=True,
        )


@pytest.fixture
def candidate(tmp_path):
    helper = "python_package/tt_torch/backend/training_forward.py"
    subprocess.run(["git", "apply", "--include", helper, PATCH], cwd=tmp_path, check=True)
    return runpy.run_path(str(tmp_path / helper))


@pytest.fixture
def fp32_scan(candidate, monkeypatch):
    # CPU cumsum has a double accumulator. Model TT-NN's FP32 accumulation
    # on the first axis using ordinary PyTorch FP32 operations in this test.
    def scan(products):
        assert products.ndim == 4 and products.dtype == torch.float32
        total = products[0]
        for i in range(1, products.size(0)):
            total = total + products[i]
        return total

    monkeypatch.setitem(candidate["_four_lane_dot"].__globals__, "_last_prefix", scan)


@pytest.mark.parametrize(
    "size,channels,kernel,stride,pad",
    [(8, 32, 1, 1, 0), (9, 8, 1, 2, 0), (16, 32, 3, 1, 1), (32, 3, 3, 2, 1), (64, 3, 7, 2, 3)],
)
def test_spatial_packing(candidate, size, channels, kernel, stride, pad):
    x = torch.arange(2 * channels * size**2, dtype=torch.float32).reshape(2, channels, size, size)
    packed, h, w = candidate["_windows"](x, (kernel, kernel), (stride, stride), (pad, pad))
    columns = F.unfold(x, kernel, padding=pad, stride=stride)
    expected = columns.reshape(2, channels, kernel, kernel, -1).permute(0, 4, 2, 3, 1)
    torch.testing.assert_close(packed, expected.reshape(2 * h * w, -1), rtol=0, atol=0)


@pytest.mark.parametrize(
    "name,size,convolutions,batch_norms,adds",
    [("tiny_cnn", 8, 1, 0, 0), ("encoder_decoder_cnn", 32, 2, 0, 0), ("resnet18", 64, 20, 20, 8)],
)
def test_training_forward_with_native_backward(
    candidate, name, size, convolutions, batch_norms, adds, fp32_scan
):
    torch.manual_seed(7)
    spec = MODELS[name]
    ref = spec.create(size).train().bfloat16()
    model = copy.deepcopy(ref)
    x = torch.randn(spec.input_shape(size, True)).bfloat16().requires_grad_()
    expected = ref(x)
    dy = torch.randn(expected.shape).bfloat16()
    expected.backward(dy)
    targets = []
    backward = []

    def fw(gm, _):
        assert torch._guards.TracingContext.get().fw_metadata.is_train
        candidate["rewrite_training_forward"](gm)
        targets.extend(n.target for n in gm.graph.nodes)
        return make_boxed_func(gm.forward)

    def bw(gm, _):
        backward.extend(n.target for n in gm.graph.nodes)
        return make_boxed_func(gm.forward)

    compiled = torch.compile(
        model, backend=aot_autograd(fw_compiler=fw, bw_compiler=bw), fullgraph=True, dynamic=False
    )
    input_tensor = x.detach().clone().requires_grad_()
    actual = compiled(input_tensor)
    actual.backward(dy)
    assert targets.count(candidate["precise_convolution"]) == convolutions
    assert targets.count(candidate["precise_batch_norm"]) == batch_norms
    assert targets.count(candidate["precise_add"]) == adds
    assert backward.count(torch.ops.aten.convolution_backward.default) >= convolutions
    for a, b in [(actual, expected), (input_tensor.grad, x.grad)] + [
        (p.grad, q.grad) for p, q in zip(model.parameters(), ref.parameters(), strict=True)
    ]:
        torch.testing.assert_close(a, b, rtol=0.05, atol=0.125)
        assert (a.float() - b.float()).norm() <= 0.04 * b.float().norm()


@pytest.mark.parametrize("size", [2, 4, 8, 16, 32])
def test_batch_norm_stats(candidate, size):
    torch.manual_seed(7)
    x = torch.randn(2, 64, size, size).bfloat16()
    weight, bias = torch.ones(64).bfloat16(), torch.zeros(64).bfloat16()
    args = (x, weight, bias, bias.clone(), weight.clone(), True, 0.1, 1e-5)
    expected = torch.ops.aten._native_batch_norm_legit_functional.default(*args)
    actual = candidate["precise_batch_norm"](*args, stat_dtypes=[v.dtype for v in expected[1:]])
    for i in (1, 2, 0, 3, 4):
        torch.testing.assert_close(
            actual[i], expected[i], rtol=0, atol=0, msg=lambda m, i=i: f"{i}: {m}"
        )


@pytest.mark.parametrize(
    "size,depth,kernel,stride", [(64, 3, 7, 2), (16, 64, 3, 1), (2, 512, 3, 1)]
)
def test_conv_rounding(candidate, size, depth, kernel, stride, fp32_scan):
    torch.manual_seed(7)
    layer = torch.nn.Conv2d(depth, 64, kernel, stride, kernel // 2, bias=False).bfloat16()
    x = torch.randn(2, depth, size, size).bfloat16()
    expected = layer(x)
    actual = candidate["precise_convolution"](
        x, layer.weight, None, layer.stride, layer.padding, (1, 1), False, (0, 0), 1
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_cumsum_axis_and_tail(candidate):
    # Exact integers keep the CPU's wider cumsum accumulator immaterial.
    x = torch.arange(8 * 27, dtype=torch.float32).reshape(8, 27).bfloat16()
    weight = (torch.arange(5 * 27).reshape(5, 3, 3, 3) % 7 - 3).bfloat16()
    expected = x.float() @ weight.permute(0, 2, 3, 1).reshape(5, 27).float().T
    torch.testing.assert_close(candidate["_four_lane_dot"](x, weight), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "dtype,groups,stride,dilation",
    [
        (torch.float32, 1, 1, 1),
        (torch.bfloat16, 2, 1, 1),
        (torch.bfloat16, 1, 3, 1),
        (torch.bfloat16, 1, 1, 2),
    ],
)
def test_unsupported_conv_stays_native(candidate, dtype, groups, stride, dilation):
    from torch.fx.experimental.proxy_tensor import make_fx

    def forward(x, w):
        return F.conv2d(x, w, stride=stride, dilation=dilation, groups=groups).relu()

    gm = make_fx(forward)(
        torch.ones(1, 8, 8, 8, dtype=dtype), torch.ones(8, 8 // groups, 3, 3, dtype=dtype)
    )
    before = gm.code
    assert any(n.target == torch.ops.aten.convolution.default for n in gm.graph.nodes)
    candidate["rewrite_training_forward"](gm)
    assert gm.code == before
