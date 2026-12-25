import json

import pytest
import torch

from profiler import cli
from profiler.compare import compare, tensor_error
from profiler.graphs import pointwise_backward
from profiler.report import report
from profiler.runner import TOLERANCES
from profiler.tensors import read_tensors
from tt_trace.artifacts import load


@pytest.fixture(scope="module")
def cpu(tmp_path_factory):
    output = tmp_path_factory.mktemp("results")
    assert cli.main(["run", "tiny_cnn", "--backend", "cpu", "--output", str(output)]) == 0
    return next((output / "tiny_cnn").iterdir())


def test_cpu_attribution_and_replay(cpu):
    manifest = load(cpu / "manifest.json")
    assert manifest["numeric_pass"]
    assert manifest["steps"] == 2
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
    assert compare(cpu, cpu)["pass"]
    assert len(compare(cpu)["tensors"]) == 8


def test_saved_inputs_and_matmul(cpu, tmp_path):
    assert (
        cli.main(
            [
                "run",
                "--reference",
                str(cpu),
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
    other = next((tmp_path / "tiny_cnn").iterdir())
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


def test_questionary_and_explicit_options(tmp_path, monkeypatch):
    answers = iter(["run", "cpu", "single_conv", "8", "float32", "native"])

    class Menu:
        def ask(self):
            return next(answers)

    monkeypatch.setattr(cli.questionary, "select", lambda *a, **kw: Menu())
    assert cli.main(["-i", "--output", str(tmp_path)]) == 0
    run = next((tmp_path / "single_conv").iterdir())
    assert len(compare(run)["tensors"]) == 6
    assert cli.main(["--output", str(tmp_path), "replay", run.name]) == 0
    assert cli.main(["compare", str(run), str(run)]) == 0
    assert cli.main(["run", "--reference", str(run), "--seed", "9"]) == 1
    with pytest.raises(SystemExit):
        cli.main(["run", "--steps", "0"])


def test_failed_worker_keeps_evidence(tmp_path):
    assert (
        cli.main(
            [
                "run",
                "single_conv",
                "--backend",
                "ttsim",
                "--tt-python",
                str(tmp_path / "missing"),
                "--output",
                str(tmp_path),
            ]
        )
        == 1
    )
    run = next((tmp_path / "single_conv").iterdir())
    assert load(run / "manifest.json")["status"] == "failed"
    assert (run / "inputs/fixture.pt").is_file()
    assert not report(run)["numeric_pass"]
    assert "Failure:" in (run / "reports/summary.md").read_text()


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
