"""Desktop capture and CLI parity, with no device required."""

import json
import shlex

import pytest
from PySide6.QtCore import QEvent, QEventLoop, Qt, QTimer
from PySide6.QtGui import QHelpEvent
from PySide6.QtWidgets import QApplication, QToolButton, QToolTip

from profiler.cli import parser
from profiler.config import catalog, resolve
from tt_explorer.compare_dialog import CompareDialog
from tt_explorer.profile_dialog import ProfileDialog, arguments, select
from tt_explorer.style import AMBER, ERROR, TEAL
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
    initial = dialog.configuration()
    assert initial["backend"] == "ttsim" and initial["noc"] is True
    assert initial["precision"] == "bfloat16"
    assert "--noc" in arguments(initial, tmp_path)
    select(fields["backend"], "cpu")
    assert not fields["fx_fusion"].isEnabled()
    assert dialog.value("noc") is False and "noc" not in dialog.configuration()
    assert resolve(tmp_path, dialog.configuration()) == resolve(tmp_path, {})
    select(fields["backend"], "ttsim")
    assert dialog.configuration() == initial
    assert not dialog.warning.isHidden()
    select(fields["experiment"], "single_conv")
    select(fields["backward"], "none")
    select(fields["noc"], True)
    assert dialog.warning.isHidden()
    assert "noc_firmware" in failure_detail("noc_at_len_be=0", dialog.configuration())
    select(fields["experiment"], "resnet18")
    assert dialog.value("backward") == "native"
    select(fields["backward"], "none")
    assert dialog.warning.isHidden()
    assert fields["backward"].isEnabled()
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


def test_presets_keep_backend_and_noc_choices(tmp_path, app):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.populate({"version": 1})
    assert resolve(tmp_path, dialog.configuration()) == resolve(tmp_path, {})
    dialog.populate({"version": 1, "backend": "ttsim"})
    assert dialog.value("noc") is False
    select(dialog.fields["noc"], True)
    select(dialog.fields["noc"], False)
    select(dialog.fields["backend"], "cpu")
    select(dialog.fields["backend"], "ttsim")
    assert "--no-noc" in arguments(dialog.configuration(), tmp_path)
    dialog.close()


@pytest.mark.parametrize("duplicate", [False, True])
def test_profile_guidance_on_fields_and_labels(tmp_path, app, duplicate):
    schema = catalog()
    schema["optimizations"]["dram_saving"]["supported"] = True
    profile = {"version": 1, "backend": "ttsim", "noc": False, "dram_saving": True}
    dialog = ProfileDialog(None, schema, tmp_path, profile if duplicate else None)
    assert dialog.value("noc") == (not duplicate)
    assert not dialog.findChildren(QToolButton, "help")
    assert "output" not in dialog.configuration()
    for key, field in {**dialog.fields, "output": dialog.directory}.items():
        assert dialog.labels[key].toolTip() == field.toolTip()
        if key in ("name", "experiment", "seed", "size"):
            assert not field.toolTip() and not field.whatsThis()
        else:
            assert field.accessibleDescription()
            assert field.whatsThis() == field.toolTip()
            for phrase in ("across runs", "Recommended:", "What to measure:", "Start with"):
                assert phrase not in field.toolTip()
    dialog.close()


def test_backward_help_distinguishes_gradient_paths(tmp_path, app):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    fields = dialog.fields
    paths = fields["backward"].accessibleDescription()
    assert "Native:" in paths and "circular buffer" in paths
    assert "Matmul:" in paths and "two matrix multiplications" in paths
    assert "1×1" in paths and "forward pass stays unchanged" in paths
    assert "BF16" in paths and "Inference only:" in paths
    assert "clears gradients" in fields["steps"].toolTip()
    select(fields["backend"], "cpu")
    assert "circular buffer" not in fields["backward"].toolTip()
    select(fields["backward"], "none")
    assert "clears gradients" not in fields["steps"].toolTip()
    select(fields["experiment"], "resnet18")
    assert "Matmul" not in fields["backward"].toolTip()
    dialog.close()


def test_profile_help_follows_workload_and_runtime(tmp_path, app):
    schema = json.loads(json.dumps(catalog()))
    schema["tolerances"]["bfloat16"] = {"atol": 0.2, "rtol": 0.06, "relative_l2": 0.03}
    dialog = ProfileDialog(None, schema, tmp_path)
    fields = dialog.fields
    select(fields["backend"], "cpu")
    assert "FP32" in fields["atol"].toolTip()
    for key in ("noc", "tt_python", "profiler_program_support_count"):
        assert not fields[key].isEnabled() and dialog.labels[key].isEnabled()
        assert "Select TT-Sim" in fields[key].toolTip()
    select(fields["backend"], "ttsim")
    for key, limit in schema["tolerances"]["bfloat16"].items():
        assert f"BF16 default when blank: {limit}" in fields[key].accessibleDescription()
    assert "Unavailable" not in fields["noc"].toolTip()
    select(fields["noc"], False)
    buffer = fields["profiler_program_support_count"]
    assert "turn on Capture NoC traffic" in buffer.toolTip()
    select(fields["noc"], True)
    assert "Unavailable" not in buffer.toolTip()
    select(fields["experiment"], "resnet18")
    assert "8,000 programs" in buffer.toolTip()
    assert "drop NoC records" in buffer.toolTip()
    assert not fields["size"].toolTip()
    backward = fields["backward"]
    assert "BatchNorm" in backward.toolTip()
    assert not backward.model().item(backward.findData("matmul")).isEnabled()
    assert dialog.value("backward") == "native"
    assert "experimental" in dialog.warning.text()
    values = dialog.configuration()
    assert values["timeout"] == 3600
    select(fields["backend"], "cpu")
    assert dialog.configuration()["timeout"] == 600
    select(fields["backend"], "ttsim")
    fields["timeout"].selectAll()
    fields["timeout"].insert("120")
    select(backward, "none")
    assert dialog.configuration()["timeout"] == 120
    assert resolve(tmp_path, values).backward == "native"
    dialog.populate({**values, "timeout": 900})
    assert dialog.configuration()["timeout"] == 900
    assert dialog.value("backward") == "native"
    with pytest.raises(ValueError, match="Unsupported backward"):
        dialog.populate({**values, "backward": "matmul"})
    select(fields["experiment"], "tiny_cnn")
    assert backward.model().item(backward.findData("matmul")).isEnabled()
    dialog.close()


def test_compiler_help(tmp_path, app):
    schema = json.loads(json.dumps(catalog()))
    dialog = ProfileDialog(None, schema, tmp_path)
    select(dialog.fields["backend"], "cpu")
    dialog.tabs.setCurrentIndex(1)
    dialog.show()
    app.processEvents()
    for key, option in schema["optimizations"].items():
        field = dialog.fields[key]
        assert field.isVisible() and not field.isEnabled()
        assert field.accessibleName() == option["label"]
        description = field.accessibleDescription()
        assert "Select TT-Sim" in description
        for line in option["help"].splitlines():
            assert line in description
        assert option["tradeoff"] in description and option["measure"] in description
        assert ("Experimental" in description) == option["experimental"]
    assert "0: baseline" in dialog.fields["optimization_level"].accessibleDescription()
    assert "Fewer output tiles" in dialog.fields["fp32_acc"].toolTip()
    assert "reduced precision" in dialog.fields["fp32_acc"].toolTip()
    dialog.close()


@pytest.mark.parametrize("tab,key", [(0, "steps"), (1, "optimization_level"), (2, "rtol")])
def test_profile_help_hover(tmp_path, app, tab, key):
    dialog = ProfileDialog(None, catalog(), tmp_path)
    select(dialog.fields["backend"], "ttsim")
    dialog.tabs.setCurrentIndex(tab)
    dialog.show()
    app.processEvents()
    initial = dialog.configuration()
    for widget in (dialog.fields[key], dialog.labels[key]):
        pos = widget.rect().center()
        app.sendEvent(widget, QHelpEvent(QEvent.Type.ToolTip, pos, widget.mapToGlobal(pos)))
        assert QToolTip.isVisible() and QToolTip.text() == widget.toolTip()
        assert QToolTip.text() == dialog.fields[key].toolTip()
        QToolTip.hideText()
    assert dialog.configuration() == initial
    dialog.close()


def test_compiler_guidance_and_resets_follow_workload(tmp_path, app):
    schema = catalog()
    for key, option in schema["optimizations"].items():
        option["supported"] = key != "dram_saving"
    dialog = ProfileDialog(None, schema, tmp_path)
    fields, compiler = dialog.fields, dialog.compiler
    select(fields["backend"], "ttsim")
    assert not fields["dram_saving"].isEnabled()
    assert "detected TT installation" in fields["dram_saving"].toolTip()
    fields["tt_python"].setText("/custom/python")
    assert fields["dram_saving"].isEnabled()
    assert "custom interpreter" in fields["dram_saving"].toolTip()
    fields["tt_python"].clear()
    select(fields["experiment"], "resnet18")
    select(fields["backward"], "none")
    assert "fixed weights" in fields["const_eval"].toolTip()
    assert not dialog.reset_compiler.isEnabled()
    initial = dialog.configuration()
    select(fields["optimization_level"], 0)
    select(fields["tt_mode"], "default")
    select(fields["const_eval_cpu"], True)
    select(fields["const_eval"], False)
    assert "Constant evaluation is Off" in fields["const_eval_cpu"].toolTip()
    assert "const_eval_cpu" not in dialog.configuration()
    for key in ("optimization_level", "const_eval", "tt_mode"):
        assert "Modified" in fields[key].toolTip()
        assert not compiler[key].reset.isHidden()
    compiler["const_eval"].reset.click()
    assert "const_eval" not in dialog.configuration()
    assert dialog.configuration()["const_eval_cpu"] is True
    assert dialog.configuration()["optimization_level"] == 0
    dialog.reset_compiler.click()
    assert dialog.configuration() == initial
    assert not dialog.reset_compiler.isEnabled()
    assert all(field.reset.isHidden() for field in compiler.values())
    dialog.close()


def test_compiler_help_with_older_catalog(tmp_path, app):
    schema = catalog()
    option = schema["optimizations"]["const_eval"]
    for field in ("recommendation", "tradeoff", "measure", "experimental"):
        del option[field]
    del option["inference_recommendation"]
    option["help"] = "Fold <constants> & reuse."
    dialog = ProfileDialog(None, schema, tmp_path)
    select(dialog.fields["experiment"], "resnet18")
    field = dialog.fields["const_eval"]
    assert "&lt;constants&gt; &amp; reuse." in field.toolTip()
    assert option["help"] in field.accessibleDescription()
    dialog.close()


def test_resnet_training_reference(tmp_path, app):
    path = tmp_path / "resnet18/cpu"
    path.mkdir(parents=True)
    meta = {
        "format": 1,
        "backend": "cpu",
        "status": "completed",
        "experiment": "resnet18",
        "seed": 7,
        "size": 32,
        "steps": 1,
        "backward": "native",
    }
    (path / "manifest.json").write_text(json.dumps(meta))
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.populate({"version": 1, "backend": "ttsim", "reference": str(path)})
    backward = dialog.fields["backward"]
    assert dialog.value("backward") == "native"
    assert resolve(tmp_path, dialog.configuration()).backward == "native"
    for choice in ("none", "matmul"):
        assert not backward.model().item(backward.findData(choice)).isEnabled()
    select(dialog.fields["reference"], None)
    assert dialog.value("backward") == "native"
    assert backward.model().item(backward.findData("none")).isEnabled()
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
    select(dialog.fields["backend"], "cpu")
    select(dialog.fields["reference"], str(path))
    for key in ("seed", "size", "backward"):
        assert not dialog.fields[key].isEnabled()
    assert not dialog.fields["seed"].toolTip()
    for key in ("size", "backward"):
        assert "selected CPU reference" in dialog.fields[key].toolTip()
    values = dialog.configuration()
    assert "seed" not in values and "size" not in values
    assert values["steps"] == 3 and values["backward"] == "none"
    assert resolve(tmp_path, values).size == 16
    assert resolve(tmp_path, {"reference": str(path)}) == resolve(tmp_path, values)
    dialog.populate(values)
    assert values == dialog.configuration()
    select(dialog.fields["reference"], None)
    for key in ("seed", "size", "backward"):
        assert dialog.fields[key].isEnabled()
        assert "Unavailable" not in dialog.fields[key].toolTip()
    assert not dialog.fields["size"].toolTip()
    assert not dialog.labels["size"].whatsThis()
    assert not dialog.fields["size"].accessibleDescription()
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
    assert button.footer.isHidden()
    monkeypatch.setattr(ProfileDialog, "exec", lambda dialog: 1)
    assert run_job(button, button.primary) == 0
    first = window.run
    assert first.meta["numeric_pass"] and first.events
    assert first.path == button.path
    assert button.progress.isHidden()
    assert TEAL in button.footer.bar.styleSheet()
    assert not button.footer.timer.isActive()
    assert button.footer.phase.text() == "Capture completed"
    assert "4 / 4 phases complete" in button.footer.summary.text()
    button.footer.logs.click()
    assert button.progress.isVisible()
    assert button.progress.logs.toPlainText().count("step=0 phase=forward") == 1
    button.progress.hide()
    button.footer.dismiss.click()
    assert button.footer.isHidden()
    assert run_job(button, lambda: button.configure("again")) == 0
    assert not button.footer.isHidden()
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
            button.footer.cancel.click()

    timer.timeout.connect(cancel)
    timer.start()
    assert (
        run_job(button, lambda: button.capture({"experiment": "single_conv", "steps": 500})) == 130
    )
    assert json.loads((button.path / "manifest.json").read_text())["cancelled"]
    assert button.footer.phase.text() == "Capture cancelled"
    assert not button.footer.timer.isActive()
    assert button.progress.isHidden()
    assert window.run is None
    window.close()


def test_capture_footer_phases_and_failure(tmp_path, app):
    window = Viewer(tmp_path)
    window.resize(520, 600)
    window.show()
    footer = window.profile.footer
    profile = {"experiment": "tiny_cnn", "backward": "native"}
    footer.start(profile)
    assert footer.bar.maximum() == 0 and footer.timer.isActive()
    footer.advance({"message": "Starting worker"})
    assert footer.phase.text() == "Starting worker"
    footer.advance(
        {
            "message": "step=0 phase=backward",
            "phase": "backward",
            "step": 0,
            "steps": 2,
            "completed": 1,
            "total": 4,
        }
    )
    app.processEvents()
    assert footer.isVisible()
    assert footer.geometry().bottom() == window.centralWidget().rect().bottom()
    assert footer.phase.alignment() == Qt.AlignmentFlag.AlignCenter
    assert footer.phase.text() == "Step 1 / 2 · Backward"
    assert (footer.bar.value(), footer.bar.maximum()) == (1, 4)
    footer.advance({"message": "Checking tensors and building reports"})
    error = "TT_FATAL: Reader indices buffer page size 132 exceeds worst-case CB size 64"
    footer.finish(1, error)
    assert ERROR in footer.bar.styleSheet()
    assert "Backward" in footer.phase.text()
    assert footer.detail.isVisible()
    assert error in footer.detail.text() and "matmul" in footer.detail.text()
    assert (footer.bar.value(), footer.bar.maximum()) == (1, 4)
    footer.start(profile)
    assert footer.detail.isHidden() and footer.cancel.isEnabled()
    footer.finish(2)
    assert AMBER in footer.bar.styleSheet()
    assert "Numerical mismatch" in footer.phase.text()
    assert footer.bar.value() == footer.bar.maximum()
    window.close()
