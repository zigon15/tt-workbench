import csv
import json
from io import StringIO
from zipfile import ZipFile

from PySide6.QtWidgets import QApplication

from tt_explorer.analysis.data import Run
from tt_explorer.exports.performance import export_run
from tt_explorer.views.optimisations import Optimisations
from tt_explorer.window import Viewer
from tt_trace.bottlenecks import breakdown, differences, run_analysis
from tt_trace.cycles import KernelSpan
from tt_trace.effectiveness import evidence, inspect_capture


def test_compiler_evidence_and_missing_fields(tmp_path):
    meta = {
        "warmup_steps": 1,
        "backward": "none",
        "optimizations": {"conv_tuning": "reuse", "conv_multiply_fusion": True},
    }
    calls = [
        {
            "id": str(i),
            "step": int(i > 0),
            "phase": "forward",
            "operation": "Conv2dDeviceOperation",
            "attributes": {"enable_activation_reuse": str(value)},
        }
        for i, value in enumerate((True, False, False))
    ]
    ir = [
        {
            "file": "shlo_frontend_model.mlir",
            "line": 3,
            "operation": "stablehlo.batch_norm_inference",
        },
        {"file": "ttnn_model.mlir", "line": 4, "operation": "ttnn.conv2d"},
        {"file": "ttnn_model.mlir", "line": 5, "operation": "ttnn.prepare_conv2d_bias"},
    ]

    def settings():
        return {s["setting"]: s for s in evidence(tmp_path, meta, calls, ir)["settings"]}

    assert settings()["enable_activation_reuse"]["status"] == "inactive"
    assert settings()["conv_multiply_fusion"]["status"] == "applied"
    assert settings()["conv_block_height"]["status"] == "unknown"
    calls[1]["attributes"]["enable_activation_reuse"] = "true"
    assert settings()["enable_activation_reuse"]["status"] == "partial"
    calls[2]["attributes"].clear()
    assert settings()["enable_activation_reuse"]["status"] == "unknown"
    ir.clear()
    assert settings()["conv_multiply_fusion"]["status"] == "unknown"


def test_optimisation_view_export(trace, profile, tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    host = Viewer(tmp_path, trace)
    dialog = Optimisations(host)
    assert dialog.tabs.count() >= 4
    dialog.close()
    run = Run(trace)
    for indices in (None, [0]):
        path = tmp_path / "measure.zip"
        export_run(run, path, indices)
        with ZipFile(path) as z:
            report = json.loads(z.read("report.json"))
            rows = list(csv.DictReader(StringIO(z.read("optimisations_settings.csv").decode())))
            assert [r["status"] for r in rows] == [
                r["status"] for r in report["optimisations"]["settings"]
            ]
            assert report["optimisations"] == run_analysis(run, indices)
            analysis = inspect_capture(trace, module="conv1" if indices else None)
            assert analysis["spans"] == report["optimisations"]["spans"]
            assert analysis["layer_costs"] == report["optimisations"]["layer_costs"]
            for key in ("bottlenecks", "spans", "layer_costs"):
                rows = list(csv.DictReader(StringIO(z.read(f"optimisations_{key}.csv").decode())))
                for csv_row, expected in zip(rows, analysis[key], strict=True):
                    for field, val in expected.items():
                        if isinstance(val, list):
                            assert json.loads(csv_row[field]) == val
                        else:
                            assert csv_row[field] == ("" if val is None else str(val))
    host.close()
    app.processEvents()


def test_disjoint_cycles_and_hidden_intervals():
    calls = [
        (KernelSpan(10, 40), "convolution"),
        (KernelSpan(20, 30), "matrix"),
        (KernelSpan(43, 50), "hidden"),
        (KernelSpan(48, 55), "halo"),
    ]
    parts = breakdown(calls)
    assert parts["overlap_cycles"] == 10
    assert parts["convolution_cycles"] == 20 and parts["matrix_cycles"] == 0
    assert parts["gap_cycles"] == 3 and parts["hidden_cycles"] == 5 and parts["halo_cycles"] == 7
    assert sum(parts.values()) == 2 * parts["span_cycles"] == 90
    assert all(v is None for v in breakdown([*calls, (None, "layout")]).values())


def test_layer_changes_keep_missing_and_rank_regressions(trace, profile):
    run = Run(trace)
    before = run_analysis(run, None)
    run.cycles[0] = KernelSpan(10, 100)
    after = run_analysis(run, [0])
    rows = differences(before, after)["layer_changes"]
    assert rows[0]["layer"] == "conv1" and rows[0]["delta_cycles"] == 70
    assert rows[1]["layer"] == "unresolved" and rows[1]["delta_cycles"] is None
