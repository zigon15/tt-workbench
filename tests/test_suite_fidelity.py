"""TT-Sim fidelity choices in suite setup and compiler overrides."""

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from profiler.api import catalog, resolve_job
from profiler.cli import parser, request_from_args
from profiler.optimizations import compiler_options
from tt_explorer.profiling.dialog import ProfileDialog
from tt_explorer.profiling.model_picker import VariantDialog
from tt_explorer.ui.controls import select
from tt_trace.artifacts import load


@pytest.fixture
def dialog(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    editor = ProfileDialog(None, catalog(), tmp_path)
    editor.show()
    app.processEvents()
    yield editor
    editor.close()
    app.processEvents()


def modes(dialog):
    profiles = resolve_job(dialog.validated()).profiles
    return {p.key: compiler_options(p.optimizations)[1].get("math_fidelity") for p in profiles}


def test_suite_fidelity_controls(dialog, monkeypatch, tmp_path):
    shared = dialog.fields["math_fidelity"]
    picker = dialog.picker
    box = picker.rows["resnet18"][4]
    assert box.isVisible() and box.isEnabled()
    assert "Math fidelity" in box.accessibleName()
    assert set(modes(dialog).values()) == {None}
    for mode in ("lofi", "hifi2", "hifi3", "hifi4", "ttnn_default"):
        select(shared, mode)
        assert set(modes(dialog).values()) == {mode}
        assert box.currentData() == mode
    select(box, "hifi3")
    assert shared.currentIndex() == -1 and "Mixed" in shared.placeholderText()
    select(picker.rows["alexnet"][4], None)
    assert modes(dialog)["alexnet"] is None
    assert modes(dialog)["resnet18"] == "hifi3"
    assert modes(dialog)["tiny_cnn"] == "ttnn_default"
    path = tmp_path / "suite.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    dialog.write()
    before = modes(dialog)
    dialog.populate(load(path))
    assert modes(dialog) == before
    assert shared.currentIndex() == -1
    args = parser().parse_args(["suite", "--config", str(path), "--math-fidelity", "hifi2"])
    job = resolve_job(request_from_args(args))
    assert all(p.optimizations["math_fidelity"] == "hifi2" for p in job.profiles)
    select(dialog.fields["backend"], "cpu")
    assert box.isHidden() and not shared.isEnabled()
    assert set(modes(dialog).values()) == {None}
    select(dialog.fields["backend"], "ttsim")
    assert modes(dialog) == before
    dialog.reset_compiler.click()
    assert set(modes(dialog).values()) == {None}


def test_variant_fidelity_inherits_and_round_trips(dialog, monkeypatch):
    picker = dialog.picker
    picker.choose(False)
    check, *_, box = picker.rows["resnet18"]
    assert not box.isEnabled()
    check.setChecked(True)
    select(box, "hifi4")
    assert modes(dialog) == {"resnet18": "hifi4"}

    def add_variant(editor):
        assert editor.options["math_fidelity"].currentData() == "hifi4"
        editor.name.setText("fast")
        select(editor.options["math_fidelity"], "lofi")
        editor.accept()
        return editor.result()

    monkeypatch.setattr(VariantDialog, "exec", add_variant)
    picker.variant_buttons["resnet18"].click()
    key = "resnet18--fast"
    assert modes(dialog) == {"resnet18": "hifi4", key: "lofi"}
    select(picker.rows[key][4], "hifi2")
    dialog.populate(dialog.validated())
    assert modes(dialog) == {"resnet18": "hifi4", key: "hifi2"}
    picker.rows[key][0].setChecked(False)
    assert dialog.value("math_fidelity") == "hifi4"
    picker.rows[key][0].setChecked(True)
    select(dialog.fields["math_fidelity"], "hifi3")
    assert set(modes(dialog).values()) == {"hifi3"}


def test_run_options_and_copies_are_independent(dialog, monkeypatch):
    picker = dialog.picker
    picker.choose(False)
    original = "resnet18"
    check, size, mode, steps, _ = picker.rows[original]
    check.setChecked(True)
    select(size, 224)
    select(mode, "none")
    steps.setValue(3)
    dialog.fields["seed"].setText("11")

    def edit(editor):
        if editor.current == original:
            assert editor.name.isHidden()
            select(editor.options["math_fidelity"], "hifi4")
            select(editor.options["fp32_acc"], True)
            select(editor.options["optimization_level"], 0)
        elif editor.name.text() == "run-2":
            assert editor.options["math_fidelity"].currentData() == "hifi4"
            assert editor.options["fp32_acc"].currentData() is True
            select(editor.options["precision"], "float32")
            select(editor.options["tt_mode"], "default")
            select(editor.options["math_fidelity"], "hifi3")
            select(editor.options["fp32_acc"], False)
        else:
            assert editor.name.text() == "run-3"
            assert editor.options["math_fidelity"].currentData() == "hifi3"
            assert editor.options["precision"].currentData() == "float32"
            editor.name.setText("run-2")
            editor.accept()
            assert not editor.result() and "already" in editor.error.text()
            editor.name.setText("another")
        editor.accept()
        return editor.result()

    monkeypatch.setattr(VariantDialog, "exec", edit)
    options, add = picker.row_actions[original]
    options.click()
    add.click()
    copy = "resnet18--run-2"
    a, b = resolve_job(dialog.validated()).profiles
    assert a.key == original and b.key == copy
    for profile in (a, b):
        assert (profile.size, profile.seed, profile.steps, profile.backward) == (224, 11, 3, "none")
        assert profile.optimizations["optimization_level"] == 0
        assert profile.tolerances == dialog.catalog["tolerances"][profile.precision]
    assert a.precision == "bfloat16" and a.tt_mode == "metadata"
    assert b.precision == "float32" and b.tt_mode == "default"
    assert a.optimizations["fp32_acc"] and not b.optimizations["fp32_acc"]
    assert modes(dialog) == {original: "hifi4", copy: "hifi3"}
    for key in ("precision", "tt_mode", "fp32_acc", "math_fidelity"):
        assert dialog.fields[key].currentIndex() == -1
    assert dialog.value("optimization_level") == 0
    suite = dialog.validated()
    dialog.populate(suite)
    assert dialog.validated() == suite
    picker.row_actions[copy][1].click()
    third = "resnet18--another"
    assert modes(dialog) == {original: "hifi4", copy: "hifi3", third: "hifi3"}
    keys = list(picker.rows)
    start = keys.index(original)
    assert keys[start : start + 3] == [original, copy, third]
    picker.row_actions[third][2].click()
    assert third not in picker.rows and dialog.validated() == suite

    # Returning to the original value must not restore an old per-run override.
    select(dialog.fields["fp32_acc"], False)
    select(dialog.fields["fp32_acc"], True)
    assert all(p.optimizations["fp32_acc"] for p in resolve_job(dialog.validated()).profiles)
    assert modes(dialog) == {original: "hifi4", copy: "hifi3"}
    dialog.reset_compiler.click()
    a, b = resolve_job(dialog.validated()).profiles
    assert a.optimizations == b.optimizations == {}
    assert a.tt_mode == b.tt_mode == "metadata"
    assert a.precision != b.precision
    picker.row_actions[copy][2].click()
    assert dialog.value("precision") == "bfloat16"
    assert modes(dialog) == {original: None}


def test_cpu_copy_cancel_rename_and_remove(dialog, monkeypatch):
    select(dialog.fields["backend"], "cpu")
    picker = dialog.picker
    picker.choose(False)
    picker.rows["tiny_mlp"][0].setChecked(True)
    add = picker.row_actions["tiny_mlp"][1]
    monkeypatch.setattr(VariantDialog, "exec", lambda editor: editor.reject())
    add.click()
    assert list(picker.rows) == dialog.catalog["benchmarks"]

    def edit(editor):
        assert set(editor.options) == {"precision"}
        if editor.current:
            editor.name.setText("bf16")
        select(editor.options["precision"], "bfloat16")
        editor.accept()
        return editor.result()

    monkeypatch.setattr(VariantDialog, "exec", edit)
    add.click()
    key = "tiny_mlp--run-2"
    picker.rows[key][0].setChecked(False)
    picker.row_actions[key][0].click()
    renamed = "tiny_mlp--bf16"
    assert key not in picker.rows and not picker.rows[renamed][0].isChecked()
    picker.rows[renamed][0].setChecked(True)
    assert picker.rows[renamed][4].isHidden()
    a, b = resolve_job(dialog.validated()).profiles
    assert a.precision == "float32" and b.precision == "bfloat16"
    assert a.optimizations == b.optimizations == {}
    picker.rows["tiny_mlp"][0].setChecked(False)
    assert dialog.validated()["profiles"][0]["variant"] == "bf16"
    picker.row_actions[renamed][2].click()
    assert dialog.validated() is None
    assert "Choose at least one model" in dialog.message.text()
