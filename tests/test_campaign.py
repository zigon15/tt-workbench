import pytest

from profiler.campaign import create, validate
from tt_trace.artifacts import save
from tt_trace.campaigns import configuration, status, store_path


def spec(tmp_path, *stages, **options):
    path = tmp_path / "search.json"
    save(path, dict(version=1, name="Search", stages=stages, min_free_gib=0, **options))
    return path


def cpu():
    return {
        "version": 1,
        "profiles": [{"version": 1, "experiment": "tiny_mlp", "backward": "none", "steps": 1}],
    }


def test_campaign_freezes_presets_and_rejects_drift(tmp_path):
    save(tmp_path / "cpu.json", cpu())
    path = spec(tmp_path, {"id": "control", "config": "cpu.json"})
    folder = create(path, tmp_path, allow_dirty=True)
    state = status(folder)
    assert state["status"] == "queued"
    save(tmp_path / "cpu.json", {})
    assert configuration(folder, state)["stages"][0]["config"]["profiles"][0]["steps"] == 1
    save(folder / "configuration.json", {})
    with pytest.raises(ValueError, match="changed"):
        configuration(folder, state)
    with pytest.raises(ValueError):
        store_path(tmp_path, "campaigns", "../test")


def test_campaign_validate_dependencies(tmp_path):
    first = {"id": "base", "config": cpu()}
    for stage in [
        first,
        {"id": "b", "confirm": "base"},
        {"id": "b", "from": "future"},
        {"id": "../a", "config": cpu()},
        {"id": "b", "shell": "ls"},
    ]:
        with pytest.raises(ValueError):
            validate(spec(tmp_path, first, stage), tmp_path)
    first["config"]["profiles"][0].update(backend="ttsim", experiment="resnet18")
    first.update(screen=True, sweeps=["baseline"])
    _, stages = validate(
        spec(
            tmp_path,
            first,
            {"id": "full", "confirm": "base"},
            {"id": "reuse", "from": "full", "variant": "default--native", "workers": 1},
        ),
        tmp_path,
    )
    assert len(stages["base"]["profiles"]) == 8
    assert stages["full"]["profiles"][0]["noc"]
    assert stages["reuse"]["workers"] == 1
