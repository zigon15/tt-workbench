import csv
import json
from io import StringIO
from zipfile import ZipFile

import pytest

from tt_explorer import command as cli
from tt_explorer.analysis.data import Run
from tt_explorer.exports.performance import export_run
from tt_trace.benchmarks import compare_metric, xla_mode_label


def test_mixed_executor_warning(trace):
    from tt_explorer.analysis.comparison import compare_runs

    a, b = Run(trace), Run(trace)
    assert xla_mode_label(a.meta) == "Unrecorded"
    assert xla_mode_label({**a.meta, "frontend": "crank"}) is None
    a.meta["tt_mode"], b.meta["tt_mode"] = "metadata", "default"
    result = compare_runs(a, b, {})
    warning = next(w for w in result["warnings"] if "TT-XLA execution modes differ" in w)
    assert "Diagnostics (metadata) → Performance (default)" in warning
    metric = compare_metric(a.meta, b.meta, "step", "span_cycles", 5)
    assert warning in metric["warnings"] and metric["change_pct"] is None


def test_older_mock_dispatches_excluded_from_view_and_exports(trace, tmp_path):
    (trace / "logs").mkdir()
    (trace / "logs/worker.log").write_text(
        "Skipping host-side CQ initialization for mock devices\n"
        "Disabling and clearing program cache on MeshDevice 9\n"
        "Skipping fabric teardown for mock/emule devices\n"
        "critical | TT_FATAL: terminal error\n"
    )
    manifest = trace / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta.update(status="failed", error="TT_FATAL: early error", events=3)
    manifest.write_text(json.dumps(meta))
    path = trace / "reports/events.json"
    events = json.loads(path.read_text())
    mock = dict(events[0], id="mock", dispatch_id=1)
    mock["input_tensors"] = [{"storage_type": {"device_id": 9}}]
    path.write_text(json.dumps([mock, *events]))
    with (trace / "traces/allocations.csv").open("a") as stream:
        stream.write("Device 9 L1,4,1000,1,-1\n")
    run = Run(trace)
    assert run.meta["error"] == "TT_FATAL: terminal error"
    assert run.meta["events"] == 2 and run.meta["mock_dispatches"] == 1
    assert [e["id"] for e in run.events] == ["e0", "e1"]
    assert "Device 9 L1" not in run.pools
    assert json.loads(manifest.read_text()) == meta
    assert len(json.loads(path.read_text())) == 3
    for indices, ids in [(None, ["e0", "e1"]), (run.matching(layer="conv1"), ["e0"])]:
        export_run(run, tmp_path / "test.zip", indices)
        with ZipFile(tmp_path / "test.zip") as archive:
            report = json.loads(archive.read("report.json"))
            assert report["run_calls"] == 2
            assert report["totals"]["event_ids"] == ids
            assert report["manifest"]["mock_dispatches"] == 1
            rows = csv.DictReader(StringIO(archive.read("operations.csv").decode()))
            assert [row["event_id"] for row in rows] == ids
            assert b"Device 9 L1" not in archive.read("memory.csv")
            assert b"terminal error" in archive.read("summary.md")


@pytest.mark.parametrize("filters", [{}, {"query": "matmul"}, {"step": 1}])
def test_profile_comparison_exports(trace, tmp_path, filters):
    from tt_explorer.analysis.comparison import compare_runs
    from tt_explorer.exports.comparison import export_comparison

    a, b = Run(trace), Run(trace)
    b.meta.update(precision="float32", optimizations={"optimization_level": 2})
    b.meta["noc_firmware"] = {"source": "brisc.cc", "sha256": "patched"}
    report = compare_runs(a, b, filters)
    assert any("precision" in warning for warning in report["warnings"])
    assert any("noc_firmware" in warning for warning in report["warnings"])
    assert any(row["setting"] == "optimization_level" for row in report["settings"])
    path = tmp_path / "compare.zip"
    export_comparison(report, path)
    with ZipFile(path) as archive:
        assert json.loads(archive.read("comparison.json")) == report
        for table in ("metrics", "groups"):
            csv_rows = list(csv.DictReader(StringIO(archive.read(table + ".csv").decode())))
            for raw, row in zip(csv_rows, report[table], strict=True):
                for k, v in row.items():
                    assert raw[k] == ("" if v is None else str(v))
    rows = {r["metric"]: r for r in report["metrics"]}
    indices = a.matching(**filters)
    assert rows["payload_bytes"]["baseline"] == a.stats.totals(indices)["payload_bytes"]
    peak = a.stats.map_maxima(indices).get(("links", "pressure_pct"))
    assert rows["pressure_pct"]["candidate"] == peak
    assert rows["pressure_pct"]["delta"] == (0 if peak is not None else None)
    assert rows["pressure_pct"]["candidate_covered"] == int(0 in indices)


def test_export_from_cli(trace, profile, tmp_path, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr("tt_explorer.window.launch", lambda *_a, **_kw: pytest.fail("opened Qt"))
    (trace / "graphs/ops.mlir").write_text("%a = stablehlo.add %arg\n%b = ttnn.relu %a\n")
    (trace / "reports/lowering.json").write_text(
        json.dumps(
            [
                {"file": "graphs/ops.mlir", "line": n, "operation": op, "nodes": ["tt_forward:mm"]}
                for n, op in enumerate(("stablehlo.add", "ttnn.relu"), 1)
            ]
        )
    )
    destination = tmp_path / "reports/optimized.zip"
    assert (
        cli.main(
            [
                "--output",
                str(tmp_path),
                "--export",
                str(destination),
                "--phase",
                "forward",
                "--clock-mhz",
                "500",
                "--link-capacity",
                "8",
            ]
        )
        == 0
    )
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        report = json.loads(archive.read("report.json"))
        assert report["totals"]["event_ids"] == ["e0"]
        assert report["operations"][0]["estimated_gb_s"] == 1.6
        assert report["steps"][0]["cycles"] == 20
        assert report["phases"][0]["phase"] == "forward"
        assert report["tensors"][0]["logical_bytes"] == 4096
        assert [b["bytes"] for b in report["memory"]] == [200, 100]
        assert len(report["transfers"]) == 2
        assert report["transfers"][0]["source"] == [0, 0]
        assert report["transfers"][0]["destinations"] == [[1, 1]]
        assert report["links"] and report["noc"][0]["ticks"] == 20
        assert report["link_capacity_bpt"] == 8
        assert report["links"][0]["pressure_pct"] == 20
        flow = json.loads(archive.read("dataflow.json"))
        assert flow == report["dataflow"]
        assert flow["associations"][0]["node_id"] == "tt_forward:mm"
        assert flow["ir_dependencies"]["graphs/ops.mlir"][1]["parents"] == ["L1"]
        assert len(flow["events"]) == 1
        for name in (
            "operations",
            "steps",
            "layers",
            "tensors",
            "memory",
            "transfers",
            "links",
            "kernels",
        ):
            records = list(csv.DictReader(StringIO(archive.read(f"{name}.csv").decode())))
            assert len(records) == len(report[name])
        assert "1 of 2 calls selected" in archive.read("summary.md").decode()
    with pytest.raises(SystemExit):
        cli.main([str(trace), "--export", str(destination), "--module", "missing"])
    with pytest.raises(SystemExit):
        cli.main([str(trace), "--link-capacity", "nan"])
    with pytest.raises(ValueError, match="zip"):
        export_run(Run(trace), trace / "manifest.json")
