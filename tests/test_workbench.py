"""Integration between the two independently installable applications."""

from profiler import cli
from tt_explorer import command
from tt_explorer.data import Run


def test_view_profile_through_compatibility_command(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["run", "single_conv"]) == 0
    run = next((tmp_path / "output/runs/single_conv").iterdir())
    assert Run(run).events
    screenshot = tmp_path / "path.png"
    assert cli.main(["visualize", run.name, "--screenshot", str(screenshot)]) == 0
    assert screenshot.read_bytes().startswith(b"\x89PNG")

    opened = []
    monkeypatch.setattr("tt_explorer.window.launch", lambda store, path, **kw: opened.append(path))
    command.main([run.name])
    assert opened == [run]
