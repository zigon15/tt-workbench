"""Desktop capture and CLI parity, with no device required."""

import json
import shlex

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from profiler.cli import parser
from profiler.config import catalog, resolve
from tt_explorer.compare_dialog import CompareDialog
from tt_explorer.profile_dialog import ProfileDialog, arguments, select
from tt_explorer.window import Viewer


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(["test", "-platform", "offscreen"])


def test_dialog_cli_parity(tmp_path, app):
    schema = catalog()
    for option in schema["optimizations"].values():
        option["supported"] = True
    dialog = ProfileDialog(None, schema, tmp_path)
    fields = dialog.fields
    assert not fields["fx_fusion"].isEnabled()
    assert resolve(tmp_path, dialog.configuration()) == resolve(tmp_path, {})
    select(fields["backend"], "ttsim")
    assert not dialog.warning.isHidden()
    select(fields["experiment"], "single_conv")
    select(fields["backward"], "none")
    select(fields["noc"], True)
    assert "zero-length" in dialog.warning.text()
    select(fields["experiment"], "resnet18")
    assert dialog.warning.isHidden()
    assert not fields["backward"].isEnabled()
    select(fields["optimization_level"], 0)
    select(fields["const_eval"], False)
    assert not fields["const_eval_cpu"].isEnabled()
    select(fields["noc"], True)
    fields["name"].setText("Level 0 'baseline'")
    profile = dialog.configuration()
    assert profile["backward"] == "none" and profile["precision"] == "bfloat16"
    assert profile["const_eval"] is False and profile["optimization_level"] == 0
    dialog.copy()
    argv = shlex.split(app.clipboard().text())[3:]
    assert argv == arguments(profile, tmp_path)
    expected = resolve(tmp_path, vars(parser().parse_args(argv)))
    assert expected == resolve(tmp_path, profile)
    dialog.populate(json.loads(json.dumps(expected.preset())))
    assert resolve(tmp_path, dialog.configuration()) == expected
    fields["steps"].setText("0")
    assert dialog.validated() is None
    dialog.close()


def test_reference_fields(tmp_path, app):
    path = tmp_path / "tiny_cnn/cpu"
    path.mkdir(parents=True)
    meta = {
        "format": 1,
        "backend": "cpu",
        "status": "completed",
        "experiment": "tiny_cnn",
        "seed": 0,
        "size": 16,
        "steps": 3,
        "backward": "none",
    }
    (path / "manifest.json").write_text(json.dumps(meta))
    dialog = ProfileDialog(None, catalog(), tmp_path)
    select(dialog.fields["reference"], str(path))
    values = dialog.configuration()
    assert "seed" not in values and "size" not in values
    assert values["steps"] == 3 and values["backward"] == "none"
    assert resolve(tmp_path, values).size == 16
    assert resolve(tmp_path, {"reference": str(path)}) == resolve(tmp_path, values)
    dialog.populate(values)
    assert values == dialog.configuration()
    with pytest.raises(ValueError, match="training or inference"):
        dialog.populate({**values, "backward": "native"})
    dialog.close()


def run_job(button, launch):
    loop = QEventLoop()
    status = []
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(60000)

    def done(code):
        status.append(code)
        loop.quit()

    button.completed.connect(done)
    launch()
    loop.exec()
    button.completed.disconnect(done)
    assert status, "No profiler completion message"
    return status[0]


def test_desktop_capture_and_duplicate(tmp_path, app, monkeypatch):
    window = Viewer(tmp_path)
    button = window.profile
    assert window.run is None
    monkeypatch.setattr(ProfileDialog, "exec", lambda dialog: 1)
    assert run_job(button, button.primary) == 0
    first = window.run
    assert first.meta["numeric_pass"] and first.events
    assert first.path == button.path
    assert run_job(button, lambda: button.configure("again")) == 0
    assert first.path != window.run.path
    assert first.meta["fixture_sha256"] == window.run.meta["fixture_sha256"]
    assert first.meta["profile"] == window.run.meta["profile"]
    window.step.setCurrentIndex(1)
    comparison = CompareDialog(window)
    assert comparison.job.wait(10000)
    app.processEvents()
    assert comparison.report["filters"]["step"] == 0
    assert comparison.metrics.topLevelItemCount() == len(comparison.report["metrics"])
    assert comparison.groups.topLevelItemCount() > 0
    assert comparison.report["warnings"] == []
    comparison.close()
    window.close()


def test_cancellation_preserves_earlier_run(tmp_path, app):
    window = Viewer(tmp_path)
    button = window.profile
    timer = QTimer()
    timer.setInterval(50)

    def cancel():
        if button.path and (button.path / "logs/worker.log").exists():
            timer.stop()
            button.cancel()

    timer.timeout.connect(cancel)
    timer.start()
    assert (
        run_job(button, lambda: button.capture({"experiment": "single_conv", "steps": 500})) == 130
    )
    assert json.loads((button.path / "manifest.json").read_text())["cancelled"]
    assert window.run is None
    window.close()
