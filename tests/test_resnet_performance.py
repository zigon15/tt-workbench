"""Check the optional compiler rewrites against ATen without a simulator."""

import runpy
import subprocess

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from profiler.api import resolve_job
from profiler.patches import PATCHES
from tt_trace.artifacts import WORKSPACE, load


def rewrite(tmp_path, name, module):
    # Extract only the new pure Python pass into a scratch directory. The suite
    # runner applies the complete series to an isolated copy for TT execution.
    path = f"python_package/tt_torch/backend/{module}.py"
    # Keep the archived rewrite regressions independent of the active catalogue.
    root = (
        PATCHES.with_name("archive") / "performance"
        if name in ("p2-bn-fold", "p6-split-k")
        else PATCHES
    )
    patch = next((root / name / "tt-xla").glob("*.patch"))
    subprocess.run(["git", "apply", "--include", path, patch], cwd=tmp_path, check=True)
    return runpy.run_path(str(tmp_path / path))[module]


def test_inference_workloads():
    job = resolve_job(load(WORKSPACE / "benchmarks/presets/resnet18-inference.json"))
    assert job.suite["workers"] == 1
    assert {p.size for p in job.profiles} == {32, 64, 224}
    for p in job.profiles:
        assert p.key == f"resnet18--infer-{p.size}"
        assert p.backward == "none" and p.precision == "bfloat16" and p.noc
        assert p.optimizations == {
            "optimization_level": 2,
            "fp32_acc": True,
            "math_fidelity": "hifi4",
        }


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("mode", ["p1", "p2", "both"])
def test_eval_rewrites(tmp_path, mode, bias):
    torch.manual_seed(7)
    x = torch.randn(2, 8, 7, 5)
    w = torch.randn(8, 4, 3, 3)
    b = torch.randn(8) if bias else None
    mean, var = torch.randn(8), torch.rand(8) + 0.5
    gamma, beta = torch.randn(8), torch.randn(8)

    def eager(x, w, b, gamma, beta, mean, var):
        y = torch.nn.functional.conv2d(x, w, b, padding=1, groups=2)
        y = torch.ops.aten._native_batch_norm_legit_no_training.default(
            y, gamma, beta, mean, var, 0.1, 1e-4
        )[0]
        return (y + x).relu()

    args = (x, w, b, gamma, beta, mean, var)
    gm = make_fx(eager)(*args)
    # AOTAutograd prunes unused tuple outputs before TT-XLA sees the graph.
    gm.graph.eliminate_dead_code()
    if mode in ("p2", "both"):
        rewrite(tmp_path, "p2-bn-fold", "fold_eval_bn")(gm)
    if mode in ("p1", "both"):
        rewrite(tmp_path, "p1-nhwc", "channels_last")(gm)
    gm.graph.lint()
    gm.recompile()
    bn = torch.ops.aten._native_batch_norm_legit_no_training.default
    assert all(n.target is not bn for n in gm.graph.nodes)
    torch.testing.assert_close(gm(*args), eager(*args), atol=1e-5, rtol=1e-5)
    # Reusing the graph must not freeze or mutate the original statistics.
    mean.add_(1)
    torch.testing.assert_close(gm(*args), eager(*args), atol=1e-5, rtol=1e-5)


def test_fold_preserves_shared_outputs_and_training(tmp_path):
    fold = rewrite(tmp_path, "p2-bn-fold", "fold_eval_bn")
    x, w = torch.randn(2, 4, 3, 3), torch.randn(4, 4, 1, 1)

    def shared(x, w, mean, var):
        y = torch.nn.functional.conv2d(x, w)
        return y, torch.ops.aten._native_batch_norm_legit_no_training.default(
            y, None, None, mean, var, 0.1, 1e-5
        )[0]

    def training(x, w, mean, var):
        y = torch.nn.functional.conv2d(x, w)
        return torch.nn.functional.batch_norm(y, mean, var, training=True)

    for fn in (shared, training):
        gm = make_fx(fn)(x, w, torch.zeros(4), torch.ones(4))
        gm.graph.eliminate_dead_code()
        gm.recompile()
        original = gm.code
        fold(gm)
        gm.recompile()
        assert gm.code == original


@pytest.mark.parametrize("size,kernel", [(1, 3), (1, 1), (2, 3)])
def test_split_k(tmp_path, size, kernel):
    split = rewrite(tmp_path, "p6-split-k", "split_small_conv")
    x = torch.randn(2, 256, size, size)
    w = torch.randn(64, 256, kernel, kernel) * 0.05
    b = torch.randn(64)

    def eager(x, w, b):
        return torch.nn.functional.conv2d(x, w, b, padding=kernel // 2)

    gm = make_fx(eager)(x, w, b)
    split(gm)
    gm.recompile()
    assert any(getattr(n.target, "__name__", "") == "split_k" for n in gm.graph.nodes) == (
        size == 1
    )
    torch.testing.assert_close(gm(x, w, b), eager(x, w, b))
