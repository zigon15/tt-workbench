"""Desktop capture and CLI parity, with no device required."""

import json
import shlex

import pytest
from PySide6.QtWidgets import QApplication

from profiler.cli import parser
from profiler.config import catalog, resolve
from tt_explorer.profile_dialog import ProfileDialog, arguments, select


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
    select(fields["experiment"], "resnet18")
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
