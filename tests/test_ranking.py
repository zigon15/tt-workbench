import json
from copy import deepcopy
from zipfile import ZipFile

import pytest
from PySide6.QtWidgets import QApplication

from profiler.api import resolve_job
from profiler.capture import manifest
from profiler.cli import main
from tt_explorer.runs.leaderboard import Leaderboard
from tt_explorer.window import Viewer
from tt_trace.artifacts import save
from tt_trace.leaderboard import leaderboard, pin, pins
from tt_trace.ranking import candidates, exclusions, winners, workload


def timed_suite(tmp_path):
    folder = tmp_path / "suites" / "example"
    info = {"build_id": "stock", "suite_id": "example"}
    state = {"suite_id": "example", "status": "failed", "models": {}, "provenance": info}
    folder.mkdir(parents=True)
    save(folder / "suite.json", state)
    rows = []
    for label, span in [("control", 100), ("winner", 75), ("broken", 10)]:
        p = resolve_job(
            {
                "version": 1,
                "experiment": "resnet18",
                "backend": "ttsim",
                "backward": "none",
                "noc": True,
                "steps": 1,
                "variant": label,
            }
        ).profiles[0]
        path = folder / "models" / p.key
        path.mkdir(parents=True)
        m = manifest(path, p, info)
        m.update(
            status="completed",
            numeric_pass=True,
            model_sha256="model",
            fixture_sha256="fixture",
            fallbacks=["aten.add"] if label == "broken" else [],
            benchmark={
                "summary": {"step": {"span_cycles": {"steps": 1, "covered": 1, "median": span}}}
            },
        )
        save(path / "manifest.json", m)
        state["models"][p.key] = {"status": "passed"}
        rows.append(p.preset())
    save(folder / "suite.json", state)
    save(folder / "configuration.json", {"version": 1, "profiles": rows})
    return folder


def test_winners_and_exclusions(tmp_path):
    folder = timed_suite(tmp_path)
    preset, ids = winners(folder)
    assert ids == ["example:resnet18--winner"]
    assert resolve_job(preset).profiles[0].variant == "winner"
    assert winners(folder, variant="control")[1] == ["example:resnet18--control"]
    with pytest.raises(ValueError, match="eligible"):
        winners(folder, variant="broken")
    meta = next(candidates(folder))[1]
    for changes in (
        {"source_changed": True},
        {"numeric_pass": False},
        {"provenance": {}},
        {"backward": "native", "training_quality": "warning"},
        {"tolerances": {}},
        {"measured_steps": 2},
        {"optimizations": {"compiler_perf_metrics": True}},
    ):
        assert exclusions({**meta, **changes})
    other = deepcopy(meta)
    other["optimizations"]["math_fidelity"] = "lofi"
    assert workload(meta) != workload(other)


def test_board_cli_and_desktop(tmp_path, capsys):
    folder = timed_suite(tmp_path)
    rows = leaderboard(tmp_path, target=90)
    assert len(rows) == 2 and rows[0]["span_cycles"] == 75
    assert rows[0]["baseline_saved_pct"] == 25 and rows[0]["remaining_cycles"] == 65
    pin(tmp_path, rows[1], "preferred")
    assert winners(folder, selections=pins(tmp_path), role="preferred")[1] == [rows[1]["run_id"]]
    args = ["--output", str(tmp_path), "leaderboard", "--model", "resnet18"]
    assert main(args) == 0
    assert "standard" in capsys.readouterr().out
    assert main([*args, "--preset", rows[0]["run_id"]]) == 0
    assert resolve_job(json.loads(capsys.readouterr().out)).profiles[0].variant == "winner"
    path = tmp_path / "results.zip"
    assert main([*args, "--export", str(path), "--json"]) == 0
    cli = json.loads(capsys.readouterr().out)
    with ZipFile(path) as archive:
        assert json.loads(archive.read("report.json"))["results"] == cli
        assert rows[0]["run_id"].encode() in archive.read("results.csv")
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    host = Viewer(tmp_path)
    board = Leaderboard(host.runs_page)
    assert board.results.topLevelItem(0).text(4) == "Standard"
    assert [r["run_id"] for r in board.visible] == [r["run_id"] for r in cli]
    board.excluded.setChecked(True)
    assert len(board.visible) == 3
    board.search.setText("broken")
    assert not board.buttons["preset"].isEnabled()
    board.close()
    host.close()
    app.processEvents()
