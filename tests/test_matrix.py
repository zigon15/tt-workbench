import json

import pytest
from PySide6.QtWidgets import QApplication

from profiler.api import catalog, resolve_job
from profiler.cli import main
from profiler.matrix import preview
from profiler.optimizations import compiler_options
from tt_explorer.profiling.dialog import ProfileDialog
from tt_explorer.profiling.sweep import SweepDialog
from tt_trace.artifacts import load, save

BASE = {"version": 1, "experiment": "resnet18", "backend": "ttsim", "backward": "none", "noc": True}


def test_matrix_validation_and_save(tmp_path, capsys):
    sweep = {
        "mode": "all",
        "axes": {"tt_mode": ["metadata", "default"], "lazy_execution": [True, False]},
    }
    result = preview(BASE, sweep, tmp_path)
    assert result["generated"] == 4 and len(result["rejected"]) == 1
    assert "metadata" in result["rejected"][0]["reason"]
    path = tmp_path / "matrix.json"
    save(path, {"config": BASE, "sweep": sweep})
    dest = tmp_path / "suite.json"
    assert main(["sweep", str(path), "--save", str(dest), "--output", str(tmp_path)]) == 0
    assert load(dest) == json.loads(capsys.readouterr().out)["suite"] == result["suite"]
    assert all(not p.noc and p.steps == 1 for p in resolve_job(load(dest)).profiles)
    result = preview(
        BASE,
        {"mode": "one", "axes": {"fx_fusion": [None, True, True], "conv_shards": ["height"]}},
        tmp_path,
    )
    assert len(result["rejected"]) == 3
    assert len(result["suite"]["profiles"]) == 2
    with pytest.raises(ValueError, match="4096"):
        preview(BASE, {"mode": "all", "axes": {"fx_fusion": [True] * 4097}}, tmp_path)


def test_native_options_and_editor(tmp_path):
    options = {
        "aot_autograd": False,
        "lazy_execution": True,
        "const_eval_inputs_to_system_memory": False,
        "weight_dtype": "bfp_bf8",
    }
    p = resolve_job({**BASE, **options}).profiles[0]
    assert compiler_options(p.optimizations) == (
        {"tt_use_aot_autograd": False, "tt_lazy_execution": True},
        {
            "enable_const_eval_inputs_to_system_memory": "false",
            "experimental_weight_dtype": "bfp_bf8",
        },
    )
    for change in ({"backward": "native"}, {"tt_mode": "default"}, {"const_eval": False}):
        with pytest.raises(ValueError):
            resolve_job({**BASE, **options, **change})
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    editor = ProfileDialog(None, catalog(), tmp_path, BASE)
    dialog = SweepDialog(editor, BASE)
    dialog.mode.setCurrentIndex(2)
    dialog.preview()
    assert dialog.rows.topLevelItemCount() == 2
    editor.populate(dialog.result_data["suite"])
    assert len(resolve_job(editor.validated()).profiles) == 2
    dialog.mode.setCurrentIndex(3)
    dialog.preview()
    assert dialog.rows.topLevelItemCount() == 4
    dialog.close()
    editor.close()
    app.processEvents()
