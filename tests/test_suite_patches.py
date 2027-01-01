"""Optional patch selection in Trace Explorer and offline comparisons."""

import csv
import json
from io import StringIO
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog

from profiler import patches
from profiler.api import catalog, resolve_job
from tt_explorer.analysis.comparison import settings
from tt_explorer.analysis.history import read_entry
from tt_explorer.exports.history import export_history
from tt_explorer.profiling.dialog import ProfileDialog
from tt_explorer.ui.controls import select
from tt_trace.artifacts import save


def test_patch_editor_and_import(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    library = tmp_path / "patches"
    monkeypatch.setattr(patches, "PATCHES", library)
    file = tmp_path / "change.diff"
    file.write_text("--- a/example\n+++ b/example\n@@ -1 +1 @@\n-before\n+after\n")
    patches.import_patch("base", "tt-mlir", file)
    dialog = ProfileDialog(None, catalog(), tmp_path)
    dialog.show()
    app.processEvents()
    dialog.picker.choose(False)
    dialog.picker.rows["tiny_mlp"][0].setChecked(True)
    assert "profiles" not in dialog.validated()
    dialog.patch_button.click()
    panel = dialog.patches
    assert dialog.tabs.currentWidget() is panel
    assert "Standard build" in panel.status.text()
    assert "standard build" in dialog.patch_button.toolTip()
    assert "+after" in panel.preview.toPlainText()
    panel.sets.item(0).setCheckState(Qt.CheckState.Checked)
    assert "Patched build" in panel.status.text()
    assert dialog.patch_button.toolTip() == "Patched build · Performance · base"
    config = dialog.validated()
    assert config["performance_patches"] == ["base"]
    assert len(config["profiles"]) == 1
    assert "performance_patches" not in config["profiles"][0]
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(file), ""))
    monkeypatch.setattr(QInputDialog, "getItem", lambda *_: ("tt-metal", True))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_, **kw: ("new", True))
    panel.add.click()
    assert (library / "new/tt-metal/01-imported.patch").read_bytes() == file.read_bytes()
    guide = (library / "new/README.md").read_text()
    assert "tt-metal/01-imported.patch" in guide
    assert "Unmeasured · unknown risk" in guide
    for title in (
        "Problem",
        "Solution",
        "Performance",
        "Validation",
        "Limitations",
        "Upstream status",
    ):
        assert f"## {title}\n" in guide
    assert dialog.validated()["performance_patches"] == ["base", "new"]
    panel.up.click()
    dialog.picker.rows["resnet18"][0].setChecked(True)
    preset = dialog.validated()
    assert resolve_job(preset).suite["performance_patches"] == ["new", "base"]
    assert all("performance_patches" not in p for p in preset["profiles"])
    dialog.populate(preset)
    assert dialog.validated() == preset
    select(dialog.fields["backend"], "cpu")
    assert not dialog.tabs.isTabVisible(dialog.patch_tab)
    assert "performance_patches" not in dialog.validated()
    select(dialog.fields["backend"], "ttsim")
    assert dialog.validated() == preset
    dialog.multi.setChecked(False)
    assert "performance_patches" not in dialog.validated()
    dialog.multi.setChecked(True)
    panel.remove.click()
    assert dialog.validated()["performance_patches"] == ["base"]
    assert (library / "new").is_dir()
    dialog.close()
    app.processEvents()


@pytest.mark.parametrize("kind", ["performance", "precision", "candidate"])
def test_snapshot_preview_and_history(tmp_path, monkeypatch, kind):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "library")
    file = tmp_path / "change.patch"
    file.write_text("original")
    name = "crank-test" if kind == "candidate" else "speed"
    patches.import_patch(name, "tt-metal", file, kind=kind)
    folder = tmp_path / "suites/example"
    row = {"version": 1, "experiment": "tiny_mlp", "backend": "ttsim"}
    if kind == "candidate":
        row.update(frontend="crank", execution="compiled")
    suite = {"version": 1, "profiles": [row], "performance_patches": [name]}
    kinds = {}
    info = patches.archive(suite, tmp_path, folder, kinds=kinds)
    suite["patch_snapshot"] = {"suite": folder.name, "sha256": info["sha256"]}
    provenance = {"performance_patches": info}
    if kind != "performance":
        provenance["patch_categories"] = kinds
    save(
        folder / "suite.json",
        {
            "suite_id": folder.name,
            "version": 1,
            "provenance": provenance,
            "models": {"tiny_mlp": {"status": "passed"}},
        },
    )
    meta = {**row, "provenance": provenance, "status": "completed"}
    (folder / "models/tiny_mlp").mkdir(parents=True)
    save(folder / "models/tiny_mlp/manifest.json", meta)
    local = patches.libraries()[kind] / name
    (local / "tt-metal/01-imported.patch").write_text("replacement")
    dialog = ProfileDialog(None, catalog(), tmp_path, suite)
    assert "original" in dialog.patches.preview.toPlainText()
    assert dialog.validated()["patch_snapshot"] == suite["patch_snapshot"]
    dialog.patches.local.click()
    assert "replacement" in dialog.patches.preview.toPlainText()
    assert "patch_snapshot" not in dialog.validated()
    retired = tmp_path / "archive" / patches.SECTIONS[kind]
    retired.mkdir(parents=True)
    local.rename(retired / name)
    dialog.close()
    dialog = ProfileDialog(None, catalog(), tmp_path, suite)
    assert name not in dialog.patches.available
    assert not dialog.patches.local.isEnabled()
    assert "original" in dialog.patches.preview.toPlainText()
    assert dialog.validated()["patch_snapshot"] == suite["patch_snapshot"]
    dialog.populate({**suite, "retry_of": folder.name})
    assert not dialog.patches.remove.isEnabled()
    select(dialog.fields["backend"], "cpu")
    assert dialog.validated() is None
    dialog.close()
    app.processEvents()

    entry = read_entry(folder)
    label = "Candidate fix" if kind == "candidate" else kind.title()
    assert f"{label} · {name}" in entry.patch_label and entry.matches(name, "suite", False)
    fields = settings(SimpleNamespace(meta=meta, occupancy=None))
    assert fields["performance_patches"] == name
    assert fields["patch_categories"] == {name: kind}
    assert fields[f"patch.{name}/tt-metal/01-imported.patch"] == info["files"][0]["sha256"]
    path = tmp_path / "history.zip"
    export_history([entry], path)
    with ZipFile(path) as archive:
        rows = json.loads(archive.read("history.json"))["metrics"]
        csv_rows = list(csv.DictReader(StringIO(archive.read("history.csv").decode())))
        assert rows and len(rows) == len(csv_rows)
        for row, csv_row in zip(rows, csv_rows, strict=True):
            assert (
                row["performance_patches"] == json.loads(csv_row["performance_patches"]) == [name]
            )
            assert (
                row["performance_patch_sha256"]
                == csv_row["performance_patch_sha256"]
                == info["sha256"]
            )
            assert (
                row["patch_categories"] == json.loads(csv_row["patch_categories"]) == {name: kind}
            )


def test_retired_sdpa_control_survives_only_with_snapshot(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    folder = tmp_path / "suites/streaming"
    profile = {
        "version": 1,
        "experiment": "tiny_mlp",
        "backend": "ttsim",
        "sdpa_precision": "hifi4-bf16",
        "math_fidelity": "hifi4",
        "fp32_acc": True,
    }
    suite = {
        "version": 1,
        "profiles": [profile],
        "performance_patches": ["sdpa-config", "sdpa-precision"],
    }
    with monkeypatch.context() as local:
        local.setattr(patches, "PATCHES", tmp_path / "old/performance")
        local.setattr(patches, "PROMOTED", frozenset())
        diff = tmp_path / "change.patch"
        diff.write_text("--- a/file\n+++ b/file\n@@ -1 +1 @@\n-old\n+saved diff\n")
        patches.import_patch("sdpa-config", "tt-mlir", diff, kind="candidate")
        patches.import_patch("sdpa-precision", "tt-mlir", diff, kind="precision")
        kinds = {}
        info = patches.archive(suite, tmp_path, folder, kinds=kinds)
    save(
        folder / "suite.json",
        {
            "suite_id": folder.name,
            "provenance": {"performance_patches": info, "patch_categories": kinds},
        },
    )
    suite["patch_snapshot"] = {"suite": folder.name, "sha256": info["sha256"]}
    dialog = ProfileDialog(None, catalog(), tmp_path, suite)
    assert "sdpa_precision" not in dialog.fields
    assert "sdpa_precision=hifi4-bf16" in dialog.patches.status.text()
    pinned = dialog.validated()
    assert pinned["profiles"][0]["sdpa_precision"] == "hifi4-bf16"
    assert patches.read_series(pinned, tmp_path)[0] == info
    assert not dialog.patches.local.isEnabled()
    dialog.patches.sets.item(1).setCheckState(Qt.CheckState.Unchecked)
    dialog.patches.sets.item(0).setCheckState(Qt.CheckState.Unchecked)
    current = dialog.validated()
    assert not current.get("performance_patches")
    assert "patch_snapshot" not in current
    assert "sdpa_precision" not in current["profiles"][0]
    assert current["profiles"][0]["fp32_acc"] is True
    dialog.close()
    app.processEvents()


def test_import_and_order_all_patch_categories(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "performance")
    diff = tmp_path / "input.patch"
    diff.write_text("performance source")
    patches.import_patch("speed", "tt-metal", diff)
    dialog = ProfileDialog(None, catalog(), tmp_path)
    picker = dialog.patches
    assert dialog.tabs.tabText(dialog.patch_tab) == "Optional patches"
    assert "Performance" in picker.sets.item(0).text()
    picker.sets.item(0).setCheckState(Qt.CheckState.Checked)
    diff.write_text("--- a/file\n+++ b/file\n@@ -1 +1 @@\n-old\n+candidate source\n")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(diff), ""))
    monkeypatch.setattr(QInputDialog, "getItem", lambda *_: ("tt-mlir", True))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_, **kw: ("guard", True))
    select(picker.kind, "candidate")
    picker.add.click()
    assert "Candidate fix · guard" in picker.sets.currentItem().text()
    assert "candidate source" in picker.preview.toPlainText()
    assert (tmp_path / "candidates/guard/tt-mlir/01-imported.patch").is_file()
    picker.up.click()
    assert dialog.validated()["performance_patches"] == ["guard", "speed"]
    assert "Candidate fix" in dialog.patch_button.toolTip()
    diff.write_text("--- a/file\n+++ b/file\n@@ -1 +1 @@\n-old\n+precision source\n")
    monkeypatch.setattr(QInputDialog, "getText", lambda *_, **kw: ("precise", True))
    select(picker.kind, "precision")
    picker.add.click()
    assert picker.sets.currentItem().text() == "Precision · precise"
    assert "precision source" in picker.preview.toPlainText()
    assert (tmp_path / "precision/precise/tt-mlir/01-imported.patch").is_file()
    picker.up.click()
    assert dialog.validated()["performance_patches"] == ["guard", "precise", "speed"]
    assert "Precision · precise" in dialog.patch_button.toolTip()
    dialog.close()
    app.processEvents()


def test_saved_precision_category_follows_snapshot(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "performance")
    diff = tmp_path / "input.patch"
    diff.write_text("old candidate")
    patches.import_patch("training-forward", "tt-xla", diff, kind="candidate")
    folder = tmp_path / "suites/previous"
    row = {"version": 1, "experiment": "tiny_mlp", "backend": "ttsim"}
    suite = {"version": 1, "profiles": [row], "patches": ["training-forward"]}
    kinds = {}
    info = patches.archive(suite, tmp_path, folder, kinds=kinds)
    provenance = {"patch_categories": kinds, "performance_patches": info}
    save(folder / "suite.json", {"suite_id": folder.name, "provenance": provenance})
    suite["patch_snapshot"] = {"suite": folder.name, "sha256": info["sha256"]}
    (tmp_path / "candidates").rename(tmp_path / "precision")
    (tmp_path / "precision/training-forward/tt-xla/01-imported.patch").write_text("new precision")
    dialog = ProfileDialog(None, catalog(), tmp_path, suite)
    picker = dialog.patches
    assert picker.sets.currentItem().text() == "Candidate fix · training-forward"
    assert "old candidate" in picker.preview.toPlainText()
    picker.local.click()
    assert picker.sets.currentItem().text() == "Precision · training-forward"
    assert "new precision" in picker.preview.toPlainText()
    assert "Precision · training-forward" in dialog.patch_button.toolTip()
    assert "patch_snapshot" not in dialog.validated()
    dialog.close()
    app.processEvents()
