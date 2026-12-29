"""Frontend boundaries exercised without a TT installation."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from profiler.api import ProfileRequest, resolve_job
from profiler.build import stack_command, stack_root
from profiler.capture import manifest
from profiler.cli import parser, request_from_args
from profiler.frontends import crank
from profiler.frontends.runtime import Runtime
from profiler.provenance import CRANK_ROOT
from profiler.scheduler import worker_count
from tt_experiments import make_model
from tt_trace.artifacts import load, save, saved_profile
from tt_trace.benchmarks import compare_metric
from tt_trace.ranking import workload
from tt_trace.traces import read_trace


def profile(**fields):
    return resolve_job(ProfileRequest(experiment="tiny_mlp", **fields)).profiles[0]


def test_defaults_and_replay(tmp_path):
    for backend, frontend in (("cpu", "pytorch"), ("ttsim", "xla")):
        p = profile(backend=backend)
        assert (p.frontend, p.execution) == (frontend, "compiled")
        meta = manifest(tmp_path, p, {})
        old = {k: v for k, v in meta.items() if k not in ("frontend", "execution")}
        assert workload(meta) == workload(old)
        assert resolve_job(saved_profile(old)).profiles == (p,)
    for mode in ("eager", "regional", "compiled"):
        args = parser().parse_args(
            ["run", "tiny_mlp", "--frontend", "crank", "--backend", "ttsim", "--execution", mode]
        )
        p = resolve_job(request_from_args(args)).profiles[0]
        assert (p.frontend, p.execution, p.tt_mode) == ("crank", mode, None)
        meta = manifest(tmp_path, p, {})
        assert resolve_job(saved_profile(meta)).profiles == (p,)
        assert "frontend" in compare_metric(old, meta, "step", "host_ns", 5)["warnings"]
        assert workload(meta) != workload(old)
    assert profile(backend="ttsim", frontend="crank").execution == "eager"


@pytest.mark.parametrize("mode", ["compiled", "regional"])
@pytest.mark.parametrize("level", [0, 1, 2])
def test_crank_optimization_levels(tmp_path, level, mode):
    args = parser().parse_args(
        [
            "run",
            "tiny_mlp",
            "--backend",
            "ttsim",
            "--frontend",
            "crank",
            "--execution",
            mode,
            "--optimization-level",
            str(level),
        ]
    )
    p = resolve_job(request_from_args(args)).profiles[0]
    assert p.optimizations == {"optimization_level": level}
    assert resolve_job(saved_profile(manifest(tmp_path, p, {}))).profiles == (p,)
    native = SimpleNamespace(
        CompileOption=SimpleNamespace(
            OPT_LEVEL="optimization_level",
            MATH_FIDELITY="math_fidelity",
            FP32_DEST_ACC_EN="fp32_dest_acc_en",
        ),
        MathFidelity=SimpleNamespace(HiFi4="HiFi4"),
    )
    expected = {"optimization_level": level}
    if level:
        expected.update(math_fidelity="HiFi4", fp32_dest_acc_en=True)
    assert crank.compiler_options(native, level) == expected
    forward = SimpleNamespace(graph_kind="forward", compile_options=expected)
    backward = SimpleNamespace(graph_kind="backward", compile_options=expected.copy())
    crank.verify_options([forward, backward], expected)
    backward.compile_options["optimization_level"] = (level + 1) % 3
    with pytest.raises(RuntimeError, match="backward graph"):
        crank.verify_options([forward, backward], expected)
    with pytest.raises(RuntimeError, match="no compiled graphs"):
        crank.verify_options([], expected)


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "cpu", "frontend": "crank"},
        {"backend": "ttsim", "frontend": "pytorch"},
        {"backend": "ttsim", "execution": "eager"},
        {"backend": "ttsim", "frontend": "crank", "tt_mode": "metadata"},
        {"backend": "ttsim", "frontend": "crank", "precision": "float32"},
        {"backend": "ttsim", "frontend": "crank", "noc": True, "device_timing": False},
        {"backend": "ttsim", "frontend": "crank", "optimizations": {"optimization_level": 1}},
        {
            "backend": "ttsim",
            "frontend": "crank",
            "execution": "compiled",
            "optimizations": {"optimization_level": 2, "fx_fusion": False},
        },
        {
            "backend": "ttsim",
            "frontend": "crank",
            "execution": "regional",
            "optimizations": {"optimization_level": 3},
        },
    ],
)
def test_invalid_selections(options):
    with pytest.raises(ValueError):
        profile(**options)


def test_isolate_builds_and_cache_writers(tmp_path):
    eager = profile(backend="ttsim", frontend="crank")
    compiled = profile(backend="ttsim", frontend="crank", execution="compiled", variant="full")
    assert worker_count([eager, compiled], 6) == 1
    assert worker_count([eager, compiled], 10, adaptive=True) == 1
    root = stack_root({"runtime": "crank"})
    assert root == CRANK_ROOT
    assert stack_command(root, "worker", tmp_path)[1].name == "crank.sh"
    mixed = [eager.preset(), profile(backend="ttsim", variant="xla").preset()]
    with pytest.raises(ValueError, match="same frontend"):
        resolve_job({"version": 1, "profiles": mixed})


def test_compile_boundaries(monkeypatch):
    compile = Mock()
    monkeypatch.setattr(torch, "compile", compile)
    model = torch.nn.Identity()
    backend = Mock()
    assert Runtime("cpu", lambda: None).prepare(model) is model
    compile.assert_not_called()
    for full in (False, True):
        Runtime("cpu", lambda: None, backend, full).prepare(model)
        compile.assert_called_with(model, backend=backend, fullgraph=full, dynamic=False)


def test_regional_dynamic_branches_and_backward():
    model = make_model("dynamic_mlp", 32)
    regions = []

    def backend(graph, inputs):
        regions.append(graph)
        return graph.forward

    regional = Runtime("cpu", lambda: None, backend, fullgraph=False).prepare(model)
    for sign in (-1.0, 1.0):
        x = torch.full((32, 32), sign, requires_grad=True)
        expected = model.output((model.project(x) * sign).relu())
        result = regional(x)
        torch.testing.assert_close(result, expected)
        targets = [x, *model.parameters()]
        torch.testing.assert_close(
            torch.autograd.grad(result.sum(), targets), torch.autograd.grad(expected.sum(), targets)
        )
    assert len(regions) >= 3


def test_eager_markers_and_gradients(tmp_path):
    """Real ATen calls plus synthetic Tracy records test only the join, never device timing."""
    (tmp_path / "graphs").mkdir()
    (tmp_path / "traces").mkdir()
    model = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.ReLU())
    x = torch.randn(2, 32, requires_grad=True)
    messages = ["TTP_STEP:0:forward"]
    with crank.eager_phase(tmp_path, "test_frontends.py", model, 0, "forward", messages.append):
        y = model(x)
    assert not model[0]._forward_hooks
    y.sum().backward()
    assert x.grad is not None
    rows = load(tmp_path / "graphs/forward_0.json")["nodes"]
    index = next(i for i, n in enumerate(rows) if n["target"] == "aten.relu.default")
    node = rows[index]
    assert node["module"] == "1"
    start = messages.index("TTP_ATEN:" + node["id"])
    messages.insert(start + 1, 'TT_DNN_DEVICE_OP: "relu", 1, 0, false, 1')
    messages.extend(['TT_DNN_DEVICE_OP: "transfer", 2, 0, false, 2', "TTP_END"])
    (tmp_path / "traces/messages.csv").write_text(
        "MessageName;total_ns\n" + "".join(f"{m};1\n" for m in messages)
    )
    events, _, links, _ = read_trace(
        tmp_path, {"format": 2, "backend": "ttsim", "frontend": "crank", "run_id": "test"}
    )
    assert [e["attribution"] for e in events] == ["source", "unresolved"]
    assert [link["node_id"] for link in links] == [node["id"]]


def test_crank_requires_simulator(monkeypatch):
    monkeypatch.delenv("TT_CRANK_USE_SIMULATOR", raising=False)
    with pytest.raises(RuntimeError, match="before import"):
        crank.initialize()


def test_crank_ir_export(tmp_path):
    directory = tmp_path / "graphs/crank/run"
    directory.mkdir(parents=True)
    save(directory / "artifacts.json", {"graphs": [{"ttir": "one.mlir", "ttnn": None}]})
    (directory / "one.mlir").write_text("example")
    crank.export_graphs(tmp_path)
    assert (tmp_path / "graphs/irs/one.mlir").read_text() == "example"


def test_strict_fallback_survives_failure(tmp_path, monkeypatch):
    import sys

    (tmp_path / "logs").mkdir()
    (tmp_path / "traces").mkdir()
    monkeypatch.setattr(crank, "initialize", lambda: torch.device("cpu"))
    monkeypatch.setitem(
        sys.modules, "tt_crank.torch", SimpleNamespace(_artifacts=None, _compile=None)
    )
    cfg = {"execution": "eager", "model_source": "model.py"}
    with pytest.raises(RuntimeError, match="strict-fallback"), crank.session(tmp_path, cfg, None):
        raise RuntimeError("tt-crank strict-fallback: op `aten::missing` would fall back")
    assert load(tmp_path / "traces/fallbacks.json") == ["aten::missing"]


@pytest.mark.skipif(os.getenv("TEST_CRANK") != "1", reason="requires the TT-Crank simulator build")
@pytest.mark.parametrize("mode", ["eager", "compiled", "regional"])
def test_crank_device_capture(tmp_path, mode):
    from profiler.api import run_profile

    request = ProfileRequest(
        experiment="dynamic_mlp" if mode == "regional" else "tiny_mlp",
        backend="ttsim",
        frontend="crank",
        execution=mode,
        size=32,
        backward="none" if mode == "compiled" else "native",
        noc=True,
        steps=1,
    )
    result = run_profile(request, output=tmp_path, allow_dirty=True)
    meta = load(result.path / "manifest.json")
    assert meta["status"] == "completed", meta.get("error")
    assert meta["fallbacks"] == [] and meta["numeric_pass"]
    assert any(e["step"] == 0 for e in load(result.path / "reports/events.json"))
    assert meta["noc_firmware"]["source"] == "brisc.cc"
    sample = next(s for s in meta["benchmark"]["samples"] if s["phase"] == "step")
    assert sample["timed_calls"] == sample["traffic_calls"] == sample["calls"] > 0
    if mode != "compiled":
        assert meta["training_quality"] == "pass"
    if mode == "regional":
        assert any("item()" in reason for reason in load(result.path / "traces/graph_breaks.json"))
    if mode == "eager":
        assert meta["attribution"].get("source", 0) > 0
    else:
        assert meta["compilation"]["crank_graphs"] >= (2 if mode == "regional" else 1)
