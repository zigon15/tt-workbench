"""Opt-in checks against a real TT-Sim library, PJRT plugin and Tracy capture."""

import os
from collections import Counter

import pytest

from profiler.cli import main
from profiler.report import report
from tt_trace.artifacts import load

pytestmark = pytest.mark.skipif(os.getenv("TEST_TTSIM") != "1", reason="requires Blackhole TT-Sim")


def test_single_conv_training(tmp_path):
    options = [
        "--allow-dirty",
        "--output",
        str(tmp_path),
        "--backend",
        "ttsim",
        "--backward",
        "matmul",
    ]
    assert main(["run", "single_conv", "--purpose", "verification", *options]) == 0
    run = next((tmp_path / "single").iterdir())
    assert load(run / "manifest.json")["numeric_pass"]
    assert len(load(run / "reports/comparison.json")["tensors"]) == 6


@pytest.mark.parametrize("level", [0, 1, 2])
def test_compiler_levels(tmp_path, level):
    args = [
        "--allow-dirty",
        "--output",
        str(tmp_path),
        "--backend",
        "ttsim",
        "--steps",
        "1",
        "--forward-only",
        "--optimization-level",
        str(level),
        "--math-fidelity",
        "hifi4",
        "--no-fx-fusion",
    ]
    assert main(["run", "single_conv", "--purpose", "verification", *args]) == 0
    run = next((tmp_path / "single").iterdir())
    meta = load(run / "manifest.json")
    assert meta["numeric_pass"] and meta["events"]
    assert meta["optimizations"]["optimization_level"] == level
    mock = load(run / "reports/mock_dispatches.json")
    events = load(run / "reports/events.json")
    assert len(mock) == meta["mock_dispatches"]
    assert len(events) == meta["events"]
    assert not {e["id"] for e in mock}.intersection(e["id"] for e in events)
    raw = (run / "traces/messages.csv").read_text()
    assert len(mock) + len(events) == raw.count("`TT_DNN_DEVICE_OP:")
    if "op_model" in meta:
        assert meta["op_model"]["grid_xy"] == [13, 10]
        assert "harvest_mask: 64" in (run / "inputs/blackhole_P150.yaml").read_text()
        assert not any(p.is_symlink() for p in (run / "logs").rglob("*"))


def test_single_conv_noc_flush(tmp_path):
    options = [
        "--allow-dirty",
        "--output",
        str(tmp_path),
        "--backend",
        "ttsim",
        "--steps",
        "1",
        "--noc",
    ]
    assert (
        main(["run", "single_conv", "--purpose", "verification", "--forward-only", *options]) == 0
    )
    run = next((tmp_path / "single").iterdir())
    meta = load(run / "manifest.json")
    traffic = load(run / "reports/noc.json")
    assert len(traffic) == meta["events"] > 0
    assert all(g["ticks"] and g["transfers"] for g in traffic)
    summary = (run / "reports/summary.md").read_text()
    assert f"NoC records for {len(traffic)}/{meta['events']} dispatches" in summary
    assert "(noc.json)" in summary


def test_resnet18_core_activity(tmp_path):
    options = [
        "--allow-dirty",
        "--output",
        str(tmp_path),
        "--backend",
        "ttsim",
        "--steps",
        "1",
        "--noc",
    ]
    assert main(["run", "resnet18", "--purpose", "verification", "--forward-only", *options]) == 0
    run = next((tmp_path / "single").iterdir())
    traffic = load(run / "reports/noc.json")
    active = {g["event_id"] for g in traffic if g["cores"] and g["transfers"]}
    if "noc_firmware" in load(run / "manifest.json"):
        # The host used to reset the profiler while the last cores were flushing.
        assert active == {event["id"] for event in load(run / "reports/events.json")}
        assert all(g["ticks"] for g in traffic)
    links = load(run / "reports/associations.json")
    modules = {link["module"] for link in links if link["event_id"] in active}
    assert {"conv1", "layer2.0.downsample.0", "layer4.1.conv2", "fc"} <= modules
    assert load(run / "traces/fallbacks.json") == []


def test_resnet18_screen_timing(tmp_path):
    args = [
        "suite",
        "--purpose",
        "verification",
        "--models",
        "resnet18",
        "--forward-only",
        "--backend",
        "ttsim",
        "--allow-dirty",
        "--output",
        str(tmp_path),
        "--screen",
        "--optimization-level",
        "2",
        "--math-fidelity",
        "hifi4",
        "--fp32-acc",
        "--conv-multiply-fusion",
        "--no-d2m-fusion",
    ]
    assert main(args) == 0
    run = next(tmp_path.glob("suites/*/models/resnet18"))
    meta = load(run / "manifest.json")
    assert meta["numeric_pass"] and meta["fallbacks"] == []
    assert meta["host_rss_by_stage"]["worker"] > 0
    assert meta["device_timing"] and not meta["noc"]
    assert not (run / "traces/noc").exists()
    assert not (run / "reports/noc.json").exists()
    sample = meta["benchmark"]["samples"][0]
    assert sample["phase"] == "step" and sample["timed_calls"] == sample["calls"] > 0
    assert sample["span_cycles"] > 0 and sample["cycles"] > 0
    assert sample["payload_bytes"] is None and sample["peak_live_bytes"] > 0


def test_two_step_attribution(tmp_path):
    # Exercise the trace independently of the separate numerical gate. The
    # compiler can exceed the BF16 limits at the ReLU boundary.
    status = main(
        [
            "run",
            "--purpose",
            "diagnostic",
            "tiny_cnn",
            "--allow-dirty",
            "--output",
            str(tmp_path),
            "--backend",
            "ttsim",
            "--backward",
            "matmul",
            "--noc",
        ]
    )
    assert status in (0, 2)
    run = next((tmp_path / "single").iterdir())
    assert load(run / "manifest.json")["status"] == "completed"
    events = load(run / "reports/events.json")
    links = load(run / "reports/associations.json")
    raw = (run / "traces/messages.csv").read_text()
    assert len(events) == raw.count("`TT_DNN_DEVICE_OP:")
    assert sum(Counter(e["attribution"] for e in events).values()) == len(events)
    assert len({e["id"] for e in events}) == len(events)
    by_id = {e["id"]: e for e in events}
    assert all(e.get("reason") for e in events if e["attribution"] == "unresolved")
    assert any(e.get("kernel_info") for e in events)
    traffic = load(run / "reports/noc.json")
    assert {g["event_id"] for g in traffic} <= by_id.keys()
    assert any(g["ticks"] and g["transfers"] for g in traffic)
    assert any(s["kind"] == "DRAM" for g in traffic for s in g["sources"])
    kernels = load(run / "reports/kernels.json")
    assert any(k["kind"] == "compute_kernels" and k["uses"] for k in kernels)
    assert any(e.get("program_cache_hit") and e["step"] == 1 for e in events)
    for step in range(2):
        for module in ("conv1", "conv2"):
            layer = [
                a for a in links if a["module"] == module and by_id[a["event_id"]]["step"] == step
            ]
            assert any(by_id[a["event_id"]]["phase"] == "forward" for a in layer)
            assert {"input_gradient", "weight_gradient"} <= {a["role"] for a in layer}
            assert all(a["fx_id"] for a in layer)
    assert report(run)["events"] == len(events)
    assert load(run / "reports/associations.json") == links
