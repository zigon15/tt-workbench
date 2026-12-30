"""Check the Crank training expression independently of device code generation."""

import ast
import copy
import subprocess

import pytest
import torch
from functorch.compile import aot_function, make_boxed_func
from torch._decomp import core_aten_decompositions
from torch._dynamo.backends.common import aot_autograd

from profiler.gradients import GradientStats
from profiler.graphs import Graphs
from profiler.probes import BatchNormProbes, expose
from profiler.provenance import CRANK_ROOT
from tt_experiments import make_model
from tt_trace.artifacts import WORKSPACE


@pytest.fixture
def training_expression(tmp_path):
    path = "tt-crank/python/tt_crank/torch/_compile.py"
    repo = CRANK_ROOT / "upstream/tt-mlir"
    if not (repo / ".git").is_dir():
        pytest.skip("requires a bootstrapped TT-Crank checkout")
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    # Start at the locked pin even when the installed tree already includes the fix.
    pin = next(
        line.split()[2]
        for line in (WORKSPACE / "revisions.aligned.lock").read_text().splitlines()
        if line.startswith("tt-mlir ")
    )
    target.write_bytes(subprocess.check_output(["git", "show", f"{pin}:{path}"], cwd=repo))
    patch = WORKSPACE / "patches/fixes/crank-batch-norm/tt-mlir/01-training.patch"
    subprocess.run(["git", "apply", "--include", path, patch], cwd=tmp_path, check=True)
    # The other functions require Crank's native extension and a simulator.
    module = ast.parse(target.read_text())
    module.body = [
        node
        for node in module.body
        if getattr(node, "name", "") in ("_training_batch_norm", "_TrainingBatchNorm")
    ]
    namespace = {"torch": torch}
    exec(compile(module, str(target), "exec"), namespace)  # noqa: S102 - trusted patch under test
    return namespace["_training_batch_norm"]


def test_decomposed_batchnorm_probes(training_expression, tmp_path):
    """Exercise the two branches of a residual block after the real AOT split."""
    (tmp_path / "graphs").mkdir()
    model = make_model("resnet18_transition", 8).bfloat16().train()
    graphs = Graphs(tmp_path, probe_relu="*")
    norm = BatchNormProbes(model, "*")
    observers = [graphs.probes, norm]

    def build(phase):
        def compiler(gm, inputs):
            _, rows = graphs.capture(gm, phase)
            return make_boxed_func(expose(gm, rows, phase, observers, gm))

        return compiler

    def backend(gm, inputs):
        graphs.capture(gm, "fx")
        for node in gm.graph.nodes:
            if node.target is torch.nn.functional.batch_norm:
                node.target = training_expression
        gm.recompile()
        return aot_autograd(
            fw_compiler=build("forward"),
            bw_compiler=build("backward"),
            decompositions=core_aten_decompositions(),
        )(gm, inputs)

    x = torch.randn(2, 128, 8, 8).bfloat16().requires_grad_()
    y = torch.compile(model, backend=backend, fullgraph=True)(x)
    assert len(norm.collect()) == 6
    assert len(graphs.probes.collect()) == 4
    y.backward(torch.randn_like(y))
    samples = norm.collect()
    assert len(samples) == 6
    assert len(graphs.probes.collect()) == 4
    assert torch.equal(
        samples["batchnorm:bn2:grad_out"], samples["batchnorm:downsample.1:grad_out"]
    )


@pytest.mark.parametrize("size", [1, 8])
@pytest.mark.parametrize("aot", [False, True])
def test_training_expression(training_expression, size, aot):
    if aot:

        def compile_graph(gm, inputs):
            return make_boxed_func(gm.forward)

        training_expression = aot_function(
            training_expression,
            fw_compiler=compile_graph,
            bw_compiler=compile_graph,
            decompositions=core_aten_decompositions(),
        )
    torch.manual_seed(0)
    ref = torch.nn.BatchNorm2d(32, momentum=0.25).bfloat16().train()
    candidate = copy.deepcopy(ref)
    for shift in (0, 2):
        x = (torch.randn(2, 32, size, size) + shift).bfloat16().requires_grad_()
        other = x.detach().clone().requires_grad_()
        dy = torch.randn_like(x)
        ref.zero_grad(set_to_none=True)
        candidate.zero_grad(set_to_none=True)
        y = ref(x)
        out = training_expression(
            other,
            candidate.running_mean,
            candidate.running_var,
            candidate.weight,
            candidate.bias,
            True,
            candidate.momentum,
            candidate.eps,
        )
        y.backward(dy)
        out.backward(dy)
        for name, expected, actual in (
            ("output", y, out),
            ("input gradient", x.grad, other.grad),
            ("weight gradient", ref.weight.grad, candidate.weight.grad),
            ("bias gradient", ref.bias.grad, candidate.bias.grad),
            ("running mean", ref.running_mean, candidate.running_mean),
            ("running variance", ref.running_var, candidate.running_var),
        ):
            metrics = GradientStats.measure(expected.detach(), actual.detach()).metrics()
            torch.testing.assert_close(
                actual,
                expected,
                atol=0.125,
                rtol=0.05,
                msg=lambda msg, label=f"{name} shift={shift}: {metrics}": f"{label}: {msg}",
            )
