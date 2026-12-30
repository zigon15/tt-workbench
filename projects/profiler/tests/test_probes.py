import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from profiler.api import ProfileRequest, resolve_job, run_profile
from profiler.capture import manifest
from profiler.cli import main, parser, request_from_args
from profiler.compare import compare, model_tensors
from profiler.fixtures import fixture_and_reference
from profiler.frontends import crank
from profiler.graphs import Graphs
from profiler.probes import BatchNormProbes, ReluProbes, expose
from profiler.tensors import fingerprint, read_tensors
from tt_trace.artifacts import load, save
from tt_trace.benchmarks import compare_metric
from tt_trace.ranking import failures
from tt_trace.traces import graph_nodes


def test_probe_request():
    args = parser().parse_args(["run", "tiny_cnn", "--probe-relu", "*"])
    job = resolve_job(request_from_args(args))
    assert job == resolve_job(ProfileRequest(experiment="tiny_cnn", probe_relu="*"))
    for overrides in ({"backward": "none"}, {"backward": "matmul"}, {"tt_mode": "default"}):
        with pytest.raises(ValueError, match="ReLU probes"):
            resolve_job(ProfileRequest(backend="ttsim", probe_relu="*", **overrides))
    for mode in ("eager", "regional"):
        with pytest.raises(ValueError, match="ReLU probes"):
            resolve_job(
                ProfileRequest(backend="ttsim", frontend="crank", execution=mode, probe_relu="*")
            )
    with pytest.raises(ValueError, match="ReLU probes"):
        resolve_job(ProfileRequest(backend="cpu", execution="regional", probe_relu="*"))
    aligned = resolve_job(ProfileRequest(backend="ttsim", stack="aligned", probe_relu="*"))
    assert aligned.profiles[0].probe_relu == "*"
    with pytest.raises(ValueError, match="No ReLU"):
        fixture_and_reference("tiny_cnn", 7, 8, backward="native", probe_relu="unknown")


def test_crank_local_batchnorm_comparison(tmp_path):
    args = parser().parse_args(
        [
            "run",
            "resnet18_block",
            "--backend",
            "ttsim",
            "--frontend",
            "crank",
            "--execution",
            "compiled",
            "--backward",
            "native",
            "--steps",
            "1",
            "--probe-batchnorm",
            "*",
            "--probe-relu",
            "*",
        ]
    )
    request = request_from_args(args)
    profile = resolve_job(request).profiles[0]
    for override in ({"execution": "regional"}, {"backward": "none"}, {"frontend": "xla"}):
        with pytest.raises(ValueError, match="BatchNorm probes|ReLU probes"):
            resolve_job({**request, **override})
    fixture, eager = fixture_and_reference(
        profile.experiment,
        7,
        8,
        backward="native",
        precision="bfloat16",
        probe_relu="*",
        probe_batchnorm="*",
    )
    assert "probe:relu#2:grad_in" in eager
    assert "batchnorm:bn1:grad_out" in eager
    for name, data in (("plain", model_tensors(eager)), ("probed", eager)):
        run = tmp_path / name
        (run / "inputs").mkdir(parents=True)
        (run / "tensors").mkdir()
        (run / "graphs").mkdir()
        meta = manifest(run, profile, {})
        meta.update(
            model_sha256="same",
            fixture_sha256=fingerprint(fixture),
            eager_sha256=fingerprint(data),
            reference_precision="bfloat16",
        )
        if name == "plain":
            meta.pop("probe_relu")
            meta.pop("probe_batchnorm")
        else:
            assert resolve_job(meta).profiles == (profile,)
            assert "BatchNorm diagnostics" in failures(meta)
            save(run / "graphs/batchnorm.json", {"bn1": 1e-5, "bn2": 1e-5})
            save(run / "graphs/forward.json", {"nodes": [{"id": "forward:x"}]})
            assert graph_nodes(run) == {"forward:x": {"id": "forward:x"}}
        save(run / "manifest.json", meta)
        torch.save(fixture, run / "inputs/fixture.pt")
        torch.save(data, run / "inputs/eager.pt")
        for phase in ("forward", "backward"):
            torch.save(
                {
                    k: v
                    for k, v in data.items()
                    if (k == "y" or k.endswith((":input", ":output"))) == (phase == "forward")
                },
                run / f"tensors/0_{phase}.pt",
            )
    result = compare(run)
    assert result["pass"]
    local = [r for r in result["tensors"] if r.get("local_reference")]
    assert len(local) == 8 and all(r["max_abs"] == 0 for r in local)
    assert result["gradient_steps"][0]["parameter_tensors"] == 6
    with pytest.raises(ValueError, match="probes differ"):
        compare(run, tmp_path / "plain")
    result = compare(run, tmp_path / "plain", model_only=True)
    assert result["pass"] and len(result["tensors"]) == 8
    assert result["cpu_reference_sha256"] == fingerprint(model_tensors(eager))
    path = run / "tensors/0_backward.pt"
    values = read_tensors(path)
    values["batchnorm:bn1:grad_out"].zero_()
    torch.save(values, path)
    checks = {row["tensor"]: row for row in compare(run)["tensors"]}
    assert not checks["local:bn1:grad_in"]["pass"]
    assert not checks["local:bn1:weight_gradient"]["pass"]
    assert checks["bn1.weight.grad"]["pass"]
    assert checks["local:bn2:grad_in"]["pass"]


def test_crank_probe_boundaries_preserve_shared_outputs():
    from torch.fx.experimental.proxy_tensor import make_fx

    x = torch.randn(2, 32, 8, 8).bfloat16()
    model = torch.nn.Sequential(torch.nn.BatchNorm2d(32))
    bn = BatchNormProbes(model, "*")
    relu = ReluProbes("*")
    gm = make_fx(lambda a: (a.float().neg().bfloat16().relu(), None))(x)
    rows = {
        n.name: {
            "module": "relu" if n.target == torch.ops.aten.relu.default else "0",
            "sequence": 4,
        }
        for n in gm.graph.nodes
    }
    run = expose(gm, rows, "forward", [relu, bn], gm)
    for value in (x, -x):
        y, missing = run(value)
        assert missing is None and torch.equal(y, (-value).relu())
        assert torch.equal(bn.collect()["batchnorm:0:output"], -value)
        assert torch.equal(relu.collect()["probe:relu#1:input"], -value)
    gm = make_fx(lambda saved, grad: (saved.float().mul(grad.float()).bfloat16(),))(x, x)
    rows = {n.name: {"module": "0"} for n in gm.graph.nodes}
    with pytest.raises(ValueError, match="Ambiguous BatchNorm"):
        bn.select(gm, rows, "backward")
    next(n for n in gm.graph.nodes if n.name.startswith("grad")).name = "tangents_1"
    run = expose(gm, rows, "backward", [bn], gm)
    (dx,) = run(x, -x)
    saved = bn.collect()
    assert torch.equal(saved["batchnorm:0:grad_in"], dx)
    assert torch.equal(saved["batchnorm:0:grad_out"], -x)


def test_batchnorm_only_hooks_the_compiler_before_model_creation(tmp_path, monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx

    for folder in ("graphs", "logs", "traces"):
        (tmp_path / folder).mkdir()
    graphs = Graphs(tmp_path)
    collection = SimpleNamespace(
        compile_stats=lambda: SimpleNamespace(
            num_graphs=1,
            num_cache_hits=0,
            total_duration_ms=1,
        )
    )
    native = SimpleNamespace(
        CompileOption=SimpleNamespace(OPT_LEVEL="optimization_level"),
        _lower_and_compile=lambda gm: gm,
    )
    artifacts = SimpleNamespace(collect_artifacts=lambda _: nullcontext(collection))
    monkeypatch.setitem(
        sys.modules, "tt_crank.torch", SimpleNamespace(_compile=native, _artifacts=artifacts)
    )
    monkeypatch.setattr(crank, "initialize", lambda: torch.device("cpu"))
    cfg = {"execution": "compiled", "probe_batchnorm": "*"}
    original = native._lower_and_compile
    with crank.session(tmp_path, cfg, graphs):
        graphs.batchnorm = BatchNormProbes(torch.nn.Sequential(torch.nn.BatchNorm2d(32)), "*")
        x = torch.randn(2, 32, 8, 8).bfloat16()
        gm = make_fx(lambda a: (a.float().neg().bfloat16(),))(x)
        for node in gm.graph.nodes:
            node.meta["nn_module_stack"] = {"n": ("0", "BatchNorm2d")}
        runner = native._lower_and_compile(gm)
        (y,) = runner(x)
        assert torch.equal(y, -x)
        assert torch.equal(graphs.batchnorm.collect()["batchnorm:0:input"], x)
    assert native._lower_and_compile is original


def test_probe_roundtrip(tmp_path, capsys):
    request = ProfileRequest(experiment="tiny_cnn", steps=1, warmup=1, probe_relu="*")
    run = run_profile(request, output=tmp_path, allow_dirty=True).path
    meta = load(run / "manifest.json")
    assert meta["status"] == "completed", meta.get("error")
    assert meta["numeric_pass"] and meta["training_quality"] == "pass"
    assert resolve_job(meta) == resolve_job(request)
    assert "ReLU diagnostics" in failures(meta)
    assert "ReLU diagnostics" in compare_metric(meta, meta, "step", "host_ns", 5)["warnings"]
    result = compare(run)
    assert [step["parameter_tensors"] for step in result["gradient_steps"]] == [2, 2]
    rows = [r for r in result["tensors"] if "probe" in r]
    assert [r["role"] for r in rows] == ["input", "output", "grad_out", "grad_in"] * 2
    assert rows[1]["mask_changes"] == rows[-1]["gate_errors"] == 0
    capsys.readouterr()
    assert main(["analyse", str(run), "--probes", "--step", "1", "--phase", "backward"]) == 0
    assert json.loads(capsys.readouterr().out)["probes"] == rows[-2:]
    path = run / "tensors/0_forward.pt"
    values = read_tensors(path)
    values["probe:relu#1:output"] = (values["probe:relu#1:output"] <= 0).float()
    torch.save(values, path)
    result = compare(run)
    assert not result["pass"] and result["training_quality"] == "pass"
    rows = [r for r in result["tensors"] if "probe" in r]
    assert rows[1]["mask_changes"] == 32 * 8 * 8
    assert rows[3]["gate_errors"] > 0
    assert rows[3]["mask_error_pct"] is None
    path = run / "tensors/0_backward.pt"
    values = read_tensors(path)
    values["probe:relu#1:grad_in"].fill_(0)
    torch.save(values, path)
    rows = [r for r in compare(run)["tensors"] if "probe" in r]
    assert rows[3]["mask_error_pct"] == pytest.approx(100)


def test_decomposed_backward_preserves_sequence_and_native_outputs():
    probes = ReluProbes("layer4.*")
    aten = torch.ops.aten
    forward = torch.fx.symbolic_trace(lambda x: (aten.relu.default(x), aten.relu.default(x.neg())))
    backward = torch.fx.symbolic_trace(
        lambda mask, dy: (aten.where.self(mask, torch.zeros_like(dy), dy), None)
    )

    def wrap(module, phase):
        rows = {
            node.name: {"sequence": i, "module": "layer4.1.relu"}
            for i, node in enumerate(module.graph.nodes)
        }
        rows["where_self" if phase == "backward" else "relu_default"]["sequence"] = 42
        return probes.wrap(module, rows, phase, module)

    x = torch.tensor([-2.0, 3.0])
    assert len(wrap(forward, "forward")(x)) == 2
    assert list(probes.collect()) == [
        f"probe:layer4.1.relu#{i}:{role}" for i in (1, 2) for role in ("input", "output")
    ]
    # A missing site must not be silently attributed to the other invocation.
    with pytest.raises(ValueError, match="identify all"):
        wrap(backward, "backward")
    probes.sites = {42: "probe:layer4.1.relu#1"}
    dx, missing = wrap(backward, "backward")(x <= 0, x)
    assert missing is None and torch.equal(dx, x.relu())
    assert torch.equal(probes.collect()["probe:layer4.1.relu#1:grad_out"], x)
