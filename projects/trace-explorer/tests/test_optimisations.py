import csv
import json
from io import StringIO
from zipfile import ZipFile

from PySide6.QtWidgets import QApplication

from tt_explorer.analysis.data import Run
from tt_explorer.exports.performance import export_run
from tt_explorer.views.optimisations import Optimisations
from tt_explorer.window import Viewer
from tt_trace.effectiveness import evidence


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


def test_optimisation_view_export(trace, tmp_path):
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
            assert report["optimisations"] == evidence(
                run.path, run.meta, run.events, run.ir, indices
            )
    host.close()
    app.processEvents()
