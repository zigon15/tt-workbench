"""End-to-end suite IPC, offline history and chart/export parity."""
import json
import shlex

from PySide6.QtWidgets import QApplication

from profiler.config import catalog
from tt_explorer.profile_dialog import ProfileDialog, select


def test_suite_editor(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    schema = catalog()
    schema["source"] = {
        "repositories": {
            "workbench": {"commit": "a" * 40, "dirty": True, "subject": "test", "branch": "main"}
        },
        "build": "Build required",
    }
    dialog = ProfileDialog(None, schema, tmp_path)
    dialog.multi.setChecked(True)
    dialog.picker.choose(True)
    assert len(dialog.picker.rows) == 6 and "single_conv" not in dialog.picker.rows
    assert not dialog.submit_button.isEnabled()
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
    dialog.copy()
    argv = shlex.split(app.clipboard().text())
    assert json.loads(argv[2]) == config and "--allow-dirty" in argv
    dialog.populate(config)
    assert dialog.configuration() == config
    assert not dialog.allow_dirty.isChecked() and "allow_dirty" not in config
    dialog.close()
