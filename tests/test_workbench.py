"""Integration between the two independently installable applications."""

from profiler import cli
from tt_explorer import command
from tt_explorer.analysis.data import Run


def test_explorer_opens_profiler_output(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "DEFAULT_RUNS", tmp_path / "output/runs")
    monkeypatch.setattr(command, "DEFAULT_RUNS", tmp_path / "output/runs")
    assert cli.main(["run", "single_conv", "--purpose", "diagnostic", "--allow-dirty"]) == 0
    run = next((tmp_path / "output/runs/single").iterdir())
    assert Run(run).events
    screenshot = tmp_path / "path.png"
    assert command.main([run.name, "--screenshot", str(screenshot)]) == 0
    assert screenshot.read_bytes().startswith(b"\x89PNG")

    opened = []
    monkeypatch.setattr("tt_explorer.window.launch", lambda store, path, **kw: opened.append(path))
    command.main([run.name])
    assert opened == [run]


def test_view_nested_layers_and_saved_source(tmp_path):
    assert (
        cli.main(
            [
                "run",
                "resnet18",
                "--purpose",
                "diagnostic",
                "--allow-dirty",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    run = Run(next((tmp_path / "single").iterdir()))
    for layer in ("conv1", "layer2.0.downsample.0", "layer4.1.conv2", "flatten", "fc"):
        assert run.matching(step=0, layer=layer)
    for stage in range(1, 5):
        for block in range(2):
            assert run.matching(step=1, layer=f"layer{stage}.{block}")
    index = run.matching(layer="conv1")[0]
    source = run.stages(index)[0].documents[0]
    assert source.path == "inputs/resnet18.py"
    assert source.line > 0
    assert "self.conv1" in source.read(run.path).splitlines()[source.line - 1]
