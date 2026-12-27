import json

import pytest
import torch

from profiler.api import ProfileRequest, resolve_job, run_profile
from profiler.cli import main, parser, request_from_args
from profiler.compare import compare
from profiler.fixtures import fixture_and_reference
from profiler.probes import ReluProbes
from profiler.tensors import read_tensors
from tt_trace.artifacts import load
from tt_trace.benchmarks import compare_metric
from tt_trace.ranking import failures


def test_probe_request():
    args = parser().parse_args(["run", "tiny_cnn", "--probe-relu", "*"])
    job = resolve_job(request_from_args(args))
    assert job == resolve_job(ProfileRequest(experiment="tiny_cnn", probe_relu="*"))
    for overrides in ({"backward": "none"}, {"backward": "matmul"}, {"tt_mode": "default"}):
        with pytest.raises(ValueError, match="ReLU probes"):
            resolve_job(ProfileRequest(backend="ttsim", probe_relu="*", **overrides))
    for mode in ("eager", "regional", "compiled"):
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
