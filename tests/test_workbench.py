"""Integration between the two independently installable applications."""

from profiler import cli
from tt_explorer.data import Run


def test_view_profile_through_compatibility_command(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    assert cli.main(["run", "single_conv", "--output", str(tmp_path)]) == 0
    run = next((tmp_path / "single_conv").iterdir())
    assert Run(run).events
    screenshot = tmp_path / "path.png"
    assert cli.main(["visualize", str(run), "--screenshot", str(screenshot)]) == 0
    assert screenshot.read_bytes().startswith(b"\x89PNG")
