import json
from types import SimpleNamespace

import pytest
import torch

from profiler import cli
from profiler.compare import compare, tensor_error
from profiler.config import TOLERANCES, resolve
from profiler.fixtures import fixture_and_reference
from profiler.graphs import Graphs, module_path, pointwise_backward
from profiler.report import report
from profiler.tensors import fingerprint, read_tensors
from tt_trace.artifacts import load


@pytest.fixture(scope="module")
def cpu(tmp_path_factory):
    output = tmp_path_factory.mktemp("results")
    assert (
        cli.main(
            [
                "run",
                "tiny_cnn",
                "--purpose",
                "diagnostic",
                "--allow-dirty",
                "--backend",
                "cpu",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    return next((output / "single").iterdir())


def test_cpu_attribution_and_replay(cpu):
    manifest = load(cpu / "manifest.json")
    assert manifest["numeric_pass"]
    assert manifest["training_quality"] == "pass"
    assert manifest["reference_precision"] == "float32"
    assert compare(cpu)["reference"] == "eager_float32"
    assert manifest["total_steps"] == 2
    assert manifest["seed"] == 7
    events = load(cpu / "reports/events.json")
    links = load(cpu / "reports/associations.json")
    assert len(events) == len({e["id"] for e in events})
    assert all(e["attribution"] == "source" for e in events)
    by_id = {e["id"]: e for e in events}
    for step in (0, 1):
        forward = [
            link
            for link in links
            if by_id[link["event_id"]]["step"] == step
            and by_id[link["event_id"]]["operation"] == "aten.convolution.default"
        ]
        assert [link["module"] for link in forward] == ["conv1", "conv2"]
        for origin in forward:
            grads = [
                link
                for link in links
                if by_id[link["event_id"]]["step"] == step and link["forward"] == origin["node_id"]
            ]
            assert {"input_gradient", "weight_gradient"} <= {l["role"] for l in grads}
            assert all(
                l["module"] == origin["module"] and l["fx_id"] == origin["fx_id"] and l["fx_id"]
                for l in grads
            )
    assert cli.main(["replay", str(cpu)]) == 0
    assert load(cpu / "reports/events.json") == events
    summary = (cpu / "reports/summary.md").read_text()
    assert f"{len(events)} source-attributed" in summary
    assert "Numerical checks: **passed**" in summary
    assert "Training quality (provisional): **pass**" in summary
    assert "## Executions" not in summary and "| Step |" not in summary
    for name in ("comparison", "events", "associations", "runtime", "groups", "lowering"):
        assert f"]({name}.json)" in summary
        assert (cpu / "reports" / f"{name}.json").is_file()
    assert "noc.json" not in summary and "kernels.json" not in summary
    assert compare(cpu, cpu)["pass"]
    assert len(compare(cpu)["tensors"]) == 8


def test_bf16_reference_with_reused_fp32_fixture(cpu, tmp_path):
    args = [
        "run",
        "--purpose",
        "verification",
        "--reference",
        str(cpu),
        "--backend",
        "cpu",
        "--precision",
        "bfloat16",
    ]
    assert cli.main([*args, "--output", str(tmp_path), "--allow-dirty"]) == 0
    run = next((tmp_path / "single").iterdir())
    meta = load(run / "manifest.json")
    assert meta["reference_precision"] == "bfloat16"
    assert meta["fixture_sha256"] == load(cpu / "manifest.json")["fixture_sha256"]
    eager = read_tensors(run / "inputs/eager.pt")
    assert all(t.dtype == torch.bfloat16 for t in eager.values())
    assert not torch.equal(eager["y"], read_tensors(cpu / "inputs/eager.pt")["y"].bfloat16())
    checks = load(run / "reports/comparison.json")
    assert checks["reference"] == "eager_bfloat16"
    assert all(row["max_abs"] == 0 for row in checks["tensors"])
    explicit = compare(run, cpu)
    assert explicit["reference"] == cpu.name
    assert explicit["tensors"][0]["max_abs"] > 0


@pytest.mark.parametrize("backward", ["native", "none"])
def test_precision_independent_fixture(backward):
    args = ("encoder_decoder_cnn", 7, 32)
    fp32, _ = fixture_and_reference(*args, backward=backward)
    bf16, expected = fixture_and_reference(*args, backward=backward, precision="bfloat16")
    assert fingerprint(bf16) == fingerprint(fp32)
    assert all(t.dtype == torch.bfloat16 and not t.requires_grad for t in expected.values())
    assert ("dy" in bf16) == ("x.grad" in expected) == (backward == "native")


def test_saved_inputs_and_matmul(cpu, tmp_path):
    assert (
        cli.main(
            [
                "run",
                "--purpose",
                "verification",
                "--reference",
                str(cpu),
                "--allow-dirty",
                "--output",
                str(tmp_path),
                "--backward",
                "matmul",
                "--backend",
                "cpu",
            ]
        )
        == 0
    )
    other = next((tmp_path / "single").iterdir())
    assert compare(other, cpu)["pass"]
    assert cli.main(["compare", str(cpu), str(other)]) == 0
    assert (
        load(other / "manifest.json")["fixture_sha256"]
        == load(cpu / "manifest.json")["fixture_sha256"]
    )
    assert read_tensors(cpu / "inputs/fixture.pt")["x"].shape == (1, 32, 8, 8)
    assert all(e["id"].startswith(other.name + ":") for e in load(other / "reports/events.json"))
    (other / "tensors/1_backward.pt").unlink()
    assert not compare(other, cpu)["pass"]
    report(other)
    assert load(other / "manifest.json")["training_quality"] == "fail"
    assert "Numerical checks: **failed**" in (other / "reports/summary.md").read_text()


def test_reference_is_rechecked_when_opening_inputs(cpu, tmp_path):
    path = tmp_path / "manifest.json"
    meta = load(cpu / "manifest.json")
    path.write_text(json.dumps(meta))
    profile = resolve(tmp_path, {"reference": str(tmp_path)})
    path.write_text(json.dumps({**meta, "status": "failed"}))
    with pytest.raises(ValueError, match="completed CPU reference"):
        fixture_and_reference(
            profile.experiment,
            profile.seed,
            profile.size,
            profile.reference,
            backward=profile.backward,
        )


def test_explicit_options(tmp_path, capsys):
    assert cli.main([]) == 0
    assert "usage: tt-profile" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["run", "-i"])
    assert (
        cli.main(
            [
                "run",
                "single_conv",
                "--purpose",
                "diagnostic",
                "--allow-dirty",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    run = next((tmp_path / "single").iterdir())
    assert len(compare(run)["tensors"]) == 6
    assert cli.main(["--output", str(tmp_path), "replay", run.name]) == 0
    assert cli.main(["compare", str(run), str(run)]) == 0
    assert cli.main(["run", "--purpose", "diagnostic", "--reference", str(run), "--seed", "9"]) == 1
    with pytest.raises(SystemExit):
        cli.main(["run", "--steps", "0"])


def test_host_test_subprocess_cannot_launch_podman():
    import subprocess

    result = subprocess.run(["podman", "--version"], capture_output=True, text=True, check=False)
    assert result.returncode and "disabled for host tests" in result.stderr


def test_failed_setup_keeps_diagnostics(tmp_path, monkeypatch):
    from profiler import provenance, workspace

    # Exercise the in-process coordinator: the missing compiler is a Python mock.
    monkeypatch.setattr(workspace, "isolated_default", lambda: False)
    monkeypatch.setattr(provenance, "UPSTREAM", tmp_path / "missing")
    assert (
        cli.main(
            [
                "run",
                "single_conv",
                "--purpose",
                "diagnostic",
                "--allow-dirty",
                "--backend",
                "ttsim",
                "--output",
                str(tmp_path),
            ]
        )
        == 1
    )
    run = next((tmp_path / "single").iterdir())
    assert load(run / "manifest.json")["status"] == "failed"
    assert not (run / "inputs/fixture.pt").exists()
    assert "Missing TT sources" in (run / "reports/summary.md").read_text()


def test_replay_corrects_failure_and_separates_mock_dispatches(tmp_path):
    for name in ("logs", "traces", "inputs"):
        (tmp_path / name).mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "format": 1,
                "experiment": "resnet18",
                "run_id": "partial",
                "backend": "ttsim",
                "tt_mode": "metadata",
                "steps": 1,
                "size": 32,
                "seed": 7,
                "precision": "bfloat16",
                "tolerances": TOLERANCES["bfloat16"],
                "backward": "none",
                "status": "failed",
                "error": "TT_FATAL: compiler probe",
                "events": 2,
            }
        )
    )
    torch.save({"y": torch.zeros(1)}, tmp_path / "inputs/eager.pt")
    (tmp_path / "logs/worker.log").write_text(
        "Skipping host-side CQ initialization for mock devices\n"
        "Disabling and clearing program cache on MeshDevice 5\n"
        "TT_FATAL: compiler probe\n"
        "Skipping fabric teardown for mock/emule devices\n"
        "TT_FATAL: invalid runtime shard\n"
        "RuntimeError: Bad StatusOr access: INTERNAL: Error code: 13\n"
    )
    (tmp_path / "traces/messages.csv").write_text(
        "MessageName;total_ns\nTTP_STEP:0:forward;1\n"
        '`TT_DNN_DEVICE_OP: "Op", 3, 0, false, 10 ->\n'
        '{"device_id":0,"op_hash":3,"global_call_count":10,'
        '"output_tensors":[{"storage_type":{"device_id":5}}]}`;2\n'
        '`TT_DNN_DEVICE_OP: "Copy", 4, 0, false, 11`;3\n'
    )
    (tmp_path / "traces/noc").mkdir()
    for _ in range(2):
        result = report(tmp_path)
        assert load(manifest)["noc_coverage"] == {"dispatches": 0, "timed": 0, "transfers": 0}
        assert load(manifest)["residency_coverage"] == {"selected": 1}
        assert load(tmp_path / "reports/comparison.json")["reference"] == "eager_float32"
        assert result["events"] == result["mock_dispatches"] == 1
        assert load(manifest)["error"] == "TT_FATAL: invalid runtime shard"
        assert load(tmp_path / "reports/mock_dispatches.json")[0]["id"] == "partial:0"
        assert load(tmp_path / "reports/events.json")[0]["id"] == "partial:1"
        summary = (tmp_path / "reports/summary.md").read_text()
        assert "invalid runtime shard" in summary and "compiler probe" not in summary
        assert "Compiler mock dispatches excluded: 1" in summary
        assert "(mock_dispatches.json)" in summary and "(kernels.json)" in summary


def test_tensor_checks():
    limits = TOLERANCES["float32"]
    x = torch.zeros(3)
    assert tensor_error(x, x, limits)["relative_l2"] == 0
    for actual in (torch.ones(3), torch.zeros(2), x + float("nan"), x + float("inf"), None):
        bad = tensor_error(x, actual, limits)
        assert not bad["pass"]
        json.dumps(bad, allow_nan=False)
    with pytest.raises(ValueError):
        pointwise_backward(x, x, x, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1, [])


def test_sequential_module_path():
    name = "getattr(getattr(L['self'].layer2, '0').downsample, '1')"
    assert module_path({"nn_module_stack": {"bn": (name, None)}}) == "layer2.0.downsample.1"


def test_tt_partition_with_saved_relu_mask(tmp_path):
    (tmp_path / "graphs").mkdir()
    graphs = Graphs(tmp_path)
    compile_graph = graphs.tt_compiler(
        lambda gm, *_: SimpleNamespace(module=gm, node_info={}), tagged=False
    )
    forward = torch.fx.symbolic_trace(lambda primals_1: primals_1 <= 0)
    mask = list(forward.graph.nodes)[1]
    mask.meta["partitioner_tag"] = "is_backward"
    compile_graph(forward, [], {})
    assert (tmp_path / "graphs/tt_forward.json").exists()
    backward = torch.fx.symbolic_trace(lambda tangents_1: tangents_1.neg())
    compile_graph(backward, [], {})
    assert (tmp_path / "graphs/tt_backward.json").exists()


def test_forward_only(tmp_path):
    options = [
        "--purpose",
        "verification",
        "--output",
        str(tmp_path),
        "--steps",
        "1",
        "--allow-dirty",
    ]
    assert cli.main(["run", "single_conv", "--forward-only", *options]) == 0
    path = next((tmp_path / "single").iterdir())
    assert load(path / "manifest.json")["backward"] == "none"
    assert len(compare(path)["tensors"]) == 1
    assert cli.main(["run", "--reference", str(path), "--backward", "native", *options]) == 1
    with pytest.raises(SystemExit):
        cli.main(["run", "--forward-only", "--backward", "native", *options])


def test_inference_fixture_and_comparison(tmp_path):
    assert (
        cli.main(
            [
                "run",
                "resnet18",
                "--purpose",
                "verification",
                "--allow-dirty",
                "--forward-only",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    path = next((tmp_path / "single").iterdir())
    meta = load(path / "manifest.json")
    assert meta["backward"] == "none"
    assert meta["batch_size"] == 1
    assert resolve(tmp_path, {"reference": str(path), "backend": "ttsim"}).backward == "none"
    assert meta["numeric_pass"]
    assert {e["phase"] for e in load(path / "reports/events.json")} == {"forward"}
    checks = load(path / "reports/comparison.json")["tensors"]
    assert [(row["step"], row["tensor"], row["shape"]) for row in checks] == [
        (0, "y", [1, 1000]),
        (1, "y", [1, 1000]),
    ]
    assert not list((path / "tensors").glob("*backward*"))
    fixture, expected = fixture_and_reference("resnet18", 7, 64, path, backward="none")
    assert fixture["x"].shape == (1, 3, 64, 64)
    assert "dy" not in fixture
    assert fingerprint(fixture) == meta["fixture_sha256"]
    assert expected.keys() == {"y"}
    assert not expected["y"].requires_grad
    torch.testing.assert_close(expected["y"], read_tensors(path / "inputs/eager.pt")["y"])
    (path / "tensors/1_forward.pt").unlink()
    assert not compare(path)["pass"]


def test_resnet18_native_backward(tmp_path):
    assert (
        cli.main(
            [
                "run",
                "resnet18",
                "--purpose",
                "verification",
                "--allow-dirty",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    run = next((tmp_path / "single").iterdir())
    meta = load(run / "manifest.json")
    assert meta["numeric_pass"] and meta["backward"] == "native"
    assert meta["batch_size"] == 2
    profile = resolve(tmp_path, {"reference": str(run), "backend": "ttsim"})
    assert profile.backward == "native"
    assert profile.size == 64
    fixture, expected = fixture_and_reference("resnet18", 7, 64, run, backward=profile.backward)
    assert fixture["x"].shape == (2, 3, 64, 64)
    assert fixture["dy"].shape == (2, 1000)
    assert fixture["bn1.num_batches_tracked"].item() == 0
    assert fingerprint(fixture) == meta["fixture_sha256"]
    assert len(expected) == 64
    events = load(run / "reports/events.json")
    links = load(run / "reports/associations.json")
    for step in (0, 1):
        ids = {e["id"] for e in events if e["step"] == step and e["phase"] == "backward"}
        layers = {a["module"] for a in links if a["event_id"] in ids}
        assert {"conv1", "layer2.0.downsample.0", "layer4.1.conv2", "fc"} <= layers
        gradients = read_tensors(run / f"tensors/{step}_backward.pt")
        assert gradients.keys() == expected.keys() - {"y"}
        for name, gradient in gradients.items():
            torch.testing.assert_close(gradient, expected[name])


def test_experiment_options(tmp_path):
    options = ["--purpose", "verification", "--output", str(tmp_path), "--allow-dirty"]
    assert cli.main(["run", "resnet18", "--size", "8", *options]) == 1
    assert cli.main(["run", "resnet18", "--backward", "matmul", *options]) == 1
    assert cli.main(["run", "tiny_cnn", "--size", "224", *options]) == 1
    assert not list(tmp_path.iterdir())

    args = ["run", "resnet18", "--size", "64", "--forward-only", "--steps", "1"]
    assert cli.main([*args, *options]) == 0
    path = next((tmp_path / "single").iterdir())
    assert load(path / "manifest.json")["size"] == 64
