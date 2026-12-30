"""End-to-end threaded capture, offline history and chart/export parity."""

import csv
import json
from io import StringIO
from zipfile import ZipFile

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog

from profiler.api import catalog, resolve_job
from profiler.cli import parser, request_from_args
from tt_explorer.analysis.data import Run
from tt_explorer.exports.history import export_history
from tt_explorer.exports.performance import export_run
from tt_explorer.profiling.dialog import ProfileDialog
from tt_explorer.ui.controls import select
from tt_explorer.window import Viewer
from tt_trace.artifacts import load
from tt_trace.benchmarks import METRICS, compare_metric


def test_suite_editor(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    schema = catalog()
    dialog = ProfileDialog(None, schema, tmp_path)
    assert dialog.multi.isChecked()
    assert list(dialog.picker.rows) == schema["benchmarks"]
    assert {"simple_transformer", "vit"} <= dialog.picker.rows.keys()
    assert "single_conv" not in dialog.picker.rows
    default = dialog.validated()
    assert default["workers"] == 6 and default["fail_fast"] is False
    assert [p["experiment"] for p in default["profiles"]] == schema["benchmarks"]
    assert next(p["size"] for p in default["profiles"] if p["experiment"] == "resnet18") == 64
    assert all(
        p["backend"] == "ttsim" and p["noc"] is True and p["backward"] == "native"
        for p in default["profiles"]
    )
    assert dialog.submit_button.isEnabled()
    dialog.allow_dirty.setChecked(True)
    assert dialog.submit_button.isEnabled()
    dialog.fields["warmup"].setText("1")
    select(dialog.picker.rows["tiny_cnn"][2], "matmul")
    select(dialog.picker.rows["tiny_mlp"][1], 64)
    select(dialog.picker.workers, 2)
    config = dialog.configuration()
    assert config["profiles"][0]["backward"] == "matmul"
    assert config["profiles"][1]["size"] == 64
    assert all(p["warmup"] == 1 for p in config["profiles"])
    path = tmp_path / "suite.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    dialog.write()
    args = parser().parse_args(["suite", "--config", str(path)])
    assert not args.allow_dirty
    assert request_from_args(args) == config
    dialog.populate(config)
    assert dialog.configuration() == config
    assert not dialog.allow_dirty.isChecked() and "allow_dirty" not in config
    config["profiles"][1]["precision"] = "float32"
    config["profiles"][1]["optimization_level"] = 0
    dialog.populate(config)
    assert dialog.configuration() == config
    dialog.fields["seed"].setText("13")
    edited = dialog.configuration()["profiles"]
    assert all(p["seed"] == 13 for p in edited)
    assert edited[1]["precision"] == "float32" and edited[1]["optimization_level"] == 0
    dialog.close()
    app.processEvents()


def test_saved_suite_keeps_selection_and_execution_settings(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    suite = {
        "version": 1,
        "workers": "auto",
        "fail_fast": True,
        "profiles": [
            {"version": 1, "experiment": name, "backend": "ttsim", "backward": "none", "noc": False}
            for name in ("tiny_mlp", "resnet18")
        ],
    }
    dialog = ProfileDialog(None, catalog(), tmp_path, suite)
    assert dialog.multi.isChecked()
    assert resolve_job(dialog.validated(), tmp_path) == resolve_job(suite, tmp_path)
    dialog.close()
    app.processEvents()


def test_adaptive_worker_controls(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    dialog = ProfileDialog(None, catalog(), tmp_path)
    picker = dialog.picker
    assert not picker.ram_target.isEnabled()
    picker.adaptive.setChecked(True)
    assert picker.workers.currentData() == 10 and picker.ram_target.isEnabled()
    picker.ram_target.setValue(78)
    select(picker.workers, 1)
    config = dialog.validated()
    assert config["adaptive_workers"] and config["workers"] == 1 and config["ram_target"] == 78
    dialog.populate(config)
    assert dialog.validated() == config
    picker.adaptive.setChecked(False)
    assert "ram_target" not in dialog.validated()
    assert dialog.validated()["workers"] == 1
    dialog.close()
    app.processEvents()


def test_desktop_suite(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    w = Viewer(tmp_path)
    w.show()
    app.processEvents()
    page = w.runs_page
    assert page.isVisible()
    profiles = [
        {"version": 1, "experiment": k, "steps": 2, "warmup": 1} for k in ("tiny_cnn", "tiny_mlp")
    ]
    loop = QEventLoop()
    QTimer.singleShot(60000, loop.quit)
    results = []

    def done(code):
        results.append(code)
        loop.quit()

    w.profile.completed.connect(done)
    w.profile.capture({"version": 1, "profiles": profiles, "workers": 2}, allow_dirty=True)
    loop.exec()
    assert results == [0], w.profile.progress.logs.toPlainText()
    assert w.profile.progress.queue.topLevelItemCount() == 2
    assert "MiB" in w.profile.progress.queue.topLevelItem(0).text(5)
    assert "2 finished" in w.profile.progress.summary.text()
    assert "MiB" in page.results.topLevelItem(0).text(12)
    assert page.isVisible() and page.results.topLevelItemCount() == 2
    folder = w.profile.suite
    meta = load(folder / "suite.json")
    assert meta["status"] == "completed"
    assert len(meta["provenance"]["repositories"]["workbench"]["commit"]) == 40
    assert page.measure.currentData() == "host_ns"
    for i in range(2):
        page.results.setCurrentItem(page.results.topLevelItem(i))
        name = page.current_model()
        run = Run(folder / "models" / name)
        assert run.meta["total_steps"] == 3
        samples = run.meta["benchmark"]["samples"]
        assert {s["step"] for s in samples} == {1, 2}
        times = [s["host_ns"] for s in samples if s["phase"] == "step"]
        assert page.trend.points[0][1] == sum(times) / 2
        for indices in (None, run.matching(step=1, phase="forward")):
            archive = tmp_path / "trace.zip"
            export_run(run, archive, indices)
            with ZipFile(archive) as zipfile:
                report = json.loads(zipfile.read("report.json"))
                rows = list(csv.DictReader(StringIO(zipfile.read("benchmarks.csv").decode())))
                assert report["run_id"] == meta["models"][name]["run_id"]
                assert len(rows) == len(report["benchmarks"]) == 3 * len(METRICS)
                for a, b in zip(rows, report["benchmarks"]):
                    assert a["metric"] == b["metric"]
                    assert (float(a["candidate"]) if a["candidate"] else None) == b["candidate"]
    page.pin.click()
    assert page.baseline_entry() == page.selected
    page.search.setText("not-in-the-run-store")
    assert not page.visible and not page.open.isEnabled()
    page.search.setText("tiny_cnn")
    assert page.selected.path == folder
    page.open.click()
    app.processEvents()
    assert w.run is not None and w.run.meta["warmup_steps"] == 1
    assert "warm-up" in w.step.itemText(1)
    w.show_runs()
    assert page.isVisible() and w.run is None
    w.close()


def test_registered_model_needs_no_ui_or_cli_branches(tmp_path, monkeypatch):
    from profiler.scheduler import reservation
    from tt_experiments import MODELS, CapturePolicy, ModelSpec, make_model

    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    extra = ModelSpec(
        "Custom network",
        "tiny_mlp",
        "TinyMLP",
        (64,),
        policy=CapturePolicy(8, 4000, "Check custom gradients"),
    )
    monkeypatch.setitem(MODELS, "custom", extra)
    dialog = ProfileDialog(None, catalog(), tmp_path)
    assert dialog.picker.rows["custom"][0].isChecked()
    dialog.multi.setChecked(False)
    select(dialog.fields["experiment"], "custom")
    assert dialog.fields["experiment"].currentText() == "Custom network"
    assert dialog.warning.text() == "Check custom gradients"
    assert dialog.picker.rows["custom"][0].text() == "Custom network"
    args = parser().parse_args(["run", "custom", "--backend", "ttsim", "--noc"])
    job = resolve_job(request_from_args(args), tmp_path)
    assert job == resolve_job(dialog.configuration(), tmp_path)
    profile = job.profiles[0]
    assert profile.timeout is None and profile.profiler_program_support_count == 4000
    assert reservation(profile) == 8
    assert make_model(profile.experiment, profile.size).fc1.in_features == 64
    dialog.close()
    app.processEvents()


def test_filtered_history_and_thresholds(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    for k, cycles in [("first", 100), ("second", 110)]:
        folder = tmp_path / "single" / k
        folder.mkdir(parents=True)
        data = {
            "format": 1,
            "experiment": "tiny_cnn",
            "backend": "ttsim",
            "run_id": k,
            "status": "completed",
            "numeric_pass": True,
            "fixture_sha256": "abc",
            "benchmark": {
                "summary": {
                    "step": {
                        "cycles": {
                            "median": cycles,
                            "min": cycles,
                            "max": cycles,
                            "covered": 1,
                            "steps": 1,
                        }
                    }
                }
            },
        }
        (folder / "manifest.json").write_text(json.dumps(data))
    w = Viewer(tmp_path)
    w.show()
    app.processEvents()
    page = w.runs_page
    page.history.setCurrentIndex(page.history.findData(""))
    page.baseline.setCurrentIndex(page.baseline.findData("first"))
    assert page.results.topLevelItem(0).text(6) == "+10.00%"
    for query, values in (("", [100, 110]), ("second", [110])):
        page.search.setText(query)
        assert [p[1] for p in page.trend.points] == values
        dest = tmp_path / "history.zip"
        export_history(page.visible, dest, page.baseline_entry())
        with ZipFile(dest) as archive:
            report = json.loads(archive.read("history.json"))
            csv_rows = list(csv.DictReader(StringIO(archive.read("history.csv").decode())))
            for rows in (csv_rows, report["metrics"]):
                measured = [r for r in rows if r["phase"] == "step" and r["metric"] == "cycles"]
                assert [float(r["candidate"]) for r in reversed(measured)] == values
                current = measured[::-1][page.trend.selected_index]
                assert current["run"] == page.selected.path.name
                assert (
                    float(current["candidate"]) == page.trend.points[page.trend.selected_index][1]
                )
                assert float(measured[0]["change_pct"]) == 10
                assert str(measured[0]["regression"]) == "True"
                assert len(rows) == len(values) * len(METRICS) * 3
    before, after = page.baseline_entry().meta, page.selected.meta
    assert not compare_metric(before, after, "step", "cycles", 10)["regression"]
    for change in ({"numeric_pass": False}, {"fixture_sha256": "def"}, {"source_changed": True}):
        row = compare_metric(before, {**after, **change}, "step", "cycles", 5)
        assert row["warnings"] and row["regression"] is None and row["delta"] is None
    w.close()
