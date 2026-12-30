"""Suite variants share a model definition but own their captures and history."""

import csv
import json
from io import StringIO
from zipfile import ZipFile

import pytest
from PySide6.QtWidgets import QApplication

from profiler import jobs
from profiler.api import catalog, resolve_job
from profiler.cli import main
from tt_explorer.analysis.history import read_entry
from tt_explorer.command import main as explorer
from tt_explorer.profiling.dialog import ProfileDialog
from tt_explorer.profiling.model_picker import VariantDialog
from tt_explorer.runs.menu import model_menu
from tt_explorer.ui.controls import select
from tt_explorer.window import Viewer
from tt_trace.artifacts import load, resolve_run, save, saved_profile, suite_profile


@pytest.mark.parametrize("variant", ["", "..", "a/b", "a:b", "a@b", "a" * 65, True, None])
def test_invalid_variant(variant):
    row = {"version": 1, "experiment": "tiny_mlp", "variant": variant}
    with pytest.raises(ValueError, match="variant"):
        resolve_job({"version": 1, "profiles": [row]})


def test_variant_editor(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    dialog = ProfileDialog(None, catalog(), tmp_path)
    picker = dialog.picker
    picker.choose(False)
    picker.rows["resnet18"][0].setChecked(True)
    select(picker.rows["resnet18"][2], "none")
    select(dialog.fields["optimization_level"], 0)

    def edit(editor):
        editor.name.setText("candidate")
        select(editor.options["optimization_level"], 2)
        select(editor.options["fp32_acc"], True)
        editor.accept()
        return editor.result()

    monkeypatch.setattr(VariantDialog, "exec", edit)
    picker.variant_buttons["resnet18"].click()
    key = "resnet18--candidate"
    select(picker.rows[key][1], 224)
    suite = dialog.validated()
    a, b = resolve_job(suite).profiles
    assert a.key == "resnet18" and a.optimizations == {"optimization_level": 0}
    assert b.key == key and b.size == 224 and b.backward == "none"
    assert b.optimizations == {"optimization_level": 2, "fp32_acc": True}
    dialog.populate(suite)
    assert dialog.validated() == suite
    picker.variant_buttons[key].click()
    assert dialog.validated() == suite
    select(dialog.fields["optimization_level"], 1)
    assert all(p["optimization_level"] == 1 for p in dialog.validated()["profiles"])
    dialog.populate({"version": 1, "experiment": "tiny_mlp"})
    assert key not in picker.rows
    dialog.close()
    app.processEvents()


def test_variant_capture_rerun_comparison_and_export(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    revision = {"commit": "a" * 40, "dirty": False}
    monkeypatch.setattr(jobs, "inspect_sources", lambda *a, **kw: ({"workbench": revision}, {}))
    row = {"version": 1, "experiment": "tiny_mlp", "steps": 1}
    profiles = [{**row, "variant": v, "size": size} for v, size in (("small", 32), ("big", 64))]
    config = {"version": 1, "profiles": profiles, "workers": 2}
    with pytest.raises(ValueError, match="distinct variant"):
        resolve_job({**config, "profiles": profiles * 2})
    preset = tmp_path / "config.json"
    save(preset, config)
    args = ["suite", "--output", str(tmp_path)]
    assert main([*args, "--purpose", "verification", "--config", str(preset)]) == 0
    folder = next((tmp_path / "suites").iterdir())
    small, big = "tiny_mlp--small", "tiny_mlp--big"
    original = read_entry(folder)
    assert list(original.models) == [small, big]
    for name, (path, meta) in original.models.items():
        assert path == folder / "models" / name
        assert meta["experiment"] == "tiny_mlp" and meta["variant"] == name.split("--")[1]
        assert resolve_job(saved_profile(meta)).profiles[0].key == name
        assert resolve_run(tmp_path, meta["run_id"]) == path
    assert main([*args, "--rerun", folder.name, "--models", big]) == 0
    latest = read_entry(folder)
    assert latest.provenance(big)["purpose"] == "verification"
    assert latest.models[small] == original.models[small]
    assert latest.attempt(big) == 2 and latest.models[big][1]["size"] == 64
    assert latest.models[big][0] != original.models[big][0]
    viewer = Viewer(tmp_path, folder)
    page = viewer.runs_page
    page.select_models([big])
    assert "big" in page.results.currentItem().text(0)
    compared = []
    monkeypatch.setattr(viewer, "compare_operations", compared.append)
    actions = {a.text(): a for a in model_menu(page).actions()}
    actions["Compare with variant"].menu().actions()[0].trigger()
    assert viewer.run.path == latest.models[big][0] and compared == [latest.models[small][0]]
    viewer.close()
    app.processEvents()
    archive = tmp_path / "history.zip"
    assert explorer([str(folder), "--export", str(archive)]) == 0
    with ZipFile(archive) as z:
        report = json.loads(z.read("history.json"))
        for table in ("history", "samples", "checks", "gradient_steps"):
            rows = list(csv.DictReader(StringIO(z.read(table + ".csv").decode())))
            for records in (rows, report["metrics" if table == "history" else table]):
                assert {(r["model"], r["variant"], int(r["attempt"])) for r in records} == {
                    (small, "small", 1),
                    (big, "big", 2),
                }
    state = load(folder / "suite.json")
    state["models"][small]["status"] = "mismatch"
    save(folder / "suite.json", state)
    retry = suite_profile(folder, retry=True)
    assert [p.key for p in resolve_job(retry).profiles] == [small]
