import csv
import json
from io import StringIO
from zipfile import ZipFile

import pytest
from PySide6.QtCore import Qt

from tt_explorer.analysis.data import Run
from tt_explorer.analysis.history import read_entry
from tt_explorer.exports.history import export_history
from tt_explorer.exports.performance import export_run
from tt_explorer.selection import Selection
from tt_explorer.views.checks import ChecksView
from tt_explorer.window import Viewer
from tt_trace.artifacts import load, save


@pytest.fixture
def gradients(trace):
    manifest = trace / "manifest.json"
    save(manifest, {**load(manifest), "numeric_pass": False, "training_quality": "warning"})
    tensors = [{"step": 0, "phase": "forward", "tensor": "y", "pass": True}]
    for name, cosine, ratio in [("a.grad", 0.98, 1.1), ("b.grad", 1.0, 0.98), ("x.grad", -0.1, 1)]:
        tensors.append(
            {
                "step": 1,
                "phase": "backward",
                "tensor": name,
                "pass": name == "b.grad",
                "max_abs": 0.03,
                "relative_l2": 0.02,
                "cosine_similarity": cosine,
                "norm_ratio": ratio,
                "sign_disagreement_pct": 0.125,
                "gradient_quality": {"a.grad": "warning", "b.grad": "pass"}.get(name),
            }
        )
    comparison = {
        "tensors": tensors,
        "training_quality": "warning",
        "gradient_steps": [
            {
                "step": 1,
                "training_quality": "warning",
                "parameter_tensors": 2,
                "cosine_similarity": 0.9981,
                "norm_ratio": 1.01,
                "sign_disagreement_pct": 0.125,
                "worst_tensor": "a.grad",
                "worst_cosine": 0.98,
            }
        ],
    }
    save(trace / "reports/comparison.json", comparison)
    return comparison


def check_csv(archive, name, rows):
    data = list(csv.DictReader(StringIO(archive.read(f"{name}.csv").decode())))
    for raw, row in zip(data, rows, strict=True):
        for key, value in row.items():
            assert raw[key] == ("" if value is None else str(value))


@pytest.mark.parametrize("phase", [None, "forward", "backward"])
def test_selected_gradient_checks_and_exports(app, trace, gradients, tmp_path, phase):
    state = Selection()
    state.run = Run(trace)
    view = ChecksView(state, {})
    state.filter()
    view.display(True, True)
    # Negative numbers and missing results sort numerically in both directions.
    view.checks.sortItems(5, Qt.SortOrder.AscendingOrder)
    assert [view.checks.item(i, 1).text() for i in range(4)] == ["x.grad", "a.grad", "b.grad", "y"]
    view.checks.sortItems(5, Qt.SortOrder.DescendingOrder)
    assert [view.checks.item(i, 1).text() for i in range(4)] == ["b.grad", "a.grad", "x.grad", "y"]
    state.filter(phase=phase)
    view.display(False, True)
    rows = [r for r in gradients["tensors"] if not phase or r["phase"] == phase]
    steps = gradients["gradient_steps"] if phase != "forward" else []
    assert view.checks.rowCount() == len(rows)
    assert view.gradient_steps.rowCount() == len(steps)
    assert view.quality.isHidden() == (not steps)
    if steps:
        assert "Warning" in view.quality.text()
        assert view.gradient_steps.item(0, 2).text() == "0.9981"
        assert view.gradient_steps.item(0, 6).text() == "a.grad"
        assert view.checks.item(1, 8).text() == "Warning"
    path = tmp_path / "selected.zip"
    export_run(state.run, path, state.indices)
    with ZipFile(path) as archive:
        report = json.loads(archive.read("report.json"))
        assert report["checks"] == rows
        assert report["gradient_steps"] == steps
        assert report["training_quality"] == ("warning" if steps else None)
        assert report["manifest"]["training_quality"] == "warning"
        check_csv(archive, "checks", rows)
        check_csv(archive, "gradient_steps", steps)
    view.close()


def test_forward_only_cosine_visible_and_exported(app, trace, tmp_path):
    row = {
        "step": 0,
        "phase": "forward",
        "tensor": "y",
        "pass": True,
        "cosine_similarity": 0.99999987,
    }
    save(trace / "reports/comparison.json", {"tensors": [row]})
    state = Selection()
    state.run = Run(trace)
    view = ChecksView(state, {})
    for phase in (None, "forward"):
        state.filter(phase=phase)
        view.display(True, True)
        assert not view.checks.isColumnHidden(5) and view.checks.isColumnHidden(8)
        assert view.checks.item(0, 5).text() == "0.99999987"
        path = tmp_path / "forward.zip"
        export_run(state.run, path, state.indices)
        with ZipFile(path) as archive:
            assert json.loads(archive.read("report.json"))["checks"] == [row]
            check_csv(archive, "checks", [row])
    view.close()


def test_dashboard_and_history_keep_both_results(app, trace, gradients, tmp_path):
    window = Viewer(tmp_path)
    window.runs_page.history.setCurrentIndex(window.runs_page.history.findData(""))
    table = window.runs_page.results
    row = table.topLevelItem(0)
    assert row.text(2) == "Mismatch"
    assert row.text(11) == "Warning"
    window.close()
    path = tmp_path / "history.zip"
    export_history([read_entry(trace)], path)
    with ZipFile(path) as archive:
        history = json.loads(archive.read("history.json"))
        assert all(row["training_quality"] == "warning" for row in history["metrics"])
        for key in ("checks", "gradient_steps"):
            check_csv(archive, key, history[key])
            assert all(r["model"] == "cnn" for r in history[key])
        assert len(history["checks"]) == len(gradients["tensors"])
        assert history["gradient_steps"][0]["worst_cosine"] == 0.98


def test_saved_cpu_failure_counts_follow_filters_and_exports(app, trace, gradients, tmp_path):
    path = trace / "manifest.json"
    meta = {
        **load(path),
        "run_id": "candidate",
        "eager_sha256": "gold",
        "tolerances": {"atol": 0.125},
    }
    save(path, meta)
    report = {
        "candidate": meta["run_id"],
        "reference": "control",
        "tolerances": meta["tolerances"],
        "cpu_reference_sha256": "gold",
        "tensors": [
            {
                **gradients["tensors"][1],
                "cpu_failures": {
                    "new": 0,
                    "resolved": 22,
                    "persistent": 6,
                    "worsened": 0,
                    "unchanged": 4,
                },
            }
        ],
    }
    save(trace / "reports/against-control.json", report)
    save(
        trace / "reports/against-old.json",
        {**report, "reference": "old", "cpu_reference_sha256": "stale"},
    )
    state = Selection()
    state.run = Run(trace)
    state.filter()
    view = ChecksView(state, {})
    view.display(True, True)
    assert view.reference.count() == 2 and view.checks.isColumnHidden(12)
    view.reference.setCurrentIndex(1)
    assert not view.checks.isColumnHidden(12)
    assert view.checks.item(1, 13).text() == "22"
    assert view.checks.item(1, 14).text() == "6"
    assert view.checks.item(1, 4).text() == "Fail"
    assert view.checks.item(2, 12).text() == "—"
    full = tmp_path / "full.zip"
    export_run(state.run, full, state.indices)
    with ZipFile(full) as archive:
        rows = json.loads(archive.read("report.json"))["checks"]
        assert len(rows) == 4 and rows[1]["cpu_persistent"] == 6
        assert "cpu_new" not in rows[0]
        check_csv(archive, "checks", rows)
    state.filter(phase="backward")
    view.display(False, True)
    assert view.checks.rowCount() == 3
    assert view.checks.item(0, 16).text() == "4"
    destination = tmp_path / "with-counts.zip"
    export_run(state.run, destination, state.indices)
    with ZipFile(destination) as archive:
        rows = json.loads(archive.read("report.json"))["checks"]
        assert len(rows) == 3 and rows[0]["cpu_failure_reference"] == "control"
        assert rows[0]["cpu_persistent"] == 6
        check_csv(archive, "checks", rows)
    view.reference.setCurrentIndex(0)
    assert view.checks.isColumnHidden(12)
    assert state.run.selected_checks()["checks"] == gradients["tensors"]
    view.close()


@pytest.mark.parametrize("phase", [None, "forward", "backward"])
def test_relu_probes_and_exports(app, trace, gradients, tmp_path, phase):
    manifest = trace / "manifest.json"
    save(manifest, {**load(manifest), "probe_relu": "*", "probe_batchnorm": "*"})
    (trace / "graphs").mkdir(exist_ok=True)
    save(trace / "graphs/batchnorm.json", {"bn1": 1e-5})
    gradients["tensors"][0].update(probe="relu#1", role="output", mask_changes=3, elements=50)
    gradients["tensors"][1].update(
        probe="relu#1", role="grad_in", gate_errors=0, mask_error_pct=75.0
    )
    gradients["tensors"].append(
        {
            **gradients["tensors"][0],
            "tensor": "local:bn1:output",
            "module": "bn1",
            "probe": "bn1",
            "local_reference": True,
            "mask_changes": None,
        }
    )
    save(trace / "reports/comparison.json", gradients)
    state = Selection()
    state.run = Run(trace)
    view = ChecksView(state, {})
    state.filter(phase=phase)
    view.display(True, True)
    assert "ReLU diagnostics" in view.check_title.text()
    assert "BatchNorm diagnostics" in view.check_title.text()
    assert all(file != "graphs/batchnorm.json" for _, file in state.run.graph_files)
    assert not view.checks.isColumnHidden(9)
    if phase != "backward":
        assert view.checks.item(0, 9).text() == "3"
    if phase != "forward":
        index = next(
            i for i in range(view.checks.rowCount()) if view.checks.item(i, 1).text() == "a.grad"
        )
        assert view.checks.item(index, 10).text() == "0"
        assert view.checks.item(index, 11).text() == "75"
    path = tmp_path / "probes.zip"
    export_run(state.run, path, state.indices)
    with ZipFile(path) as archive:
        rows = [r for r in gradients["tensors"] if not phase or r["phase"] == phase]
        assert json.loads(archive.read("report.json"))["checks"] == rows
        check_csv(archive, "checks", rows)
    view.close()
