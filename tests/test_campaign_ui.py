from PySide6.QtWidgets import QApplication

from profiler.campaign import create
from profiler.cli import parser
from tt_explorer.runs.campaigns import CampaignDialog
from tt_explorer.runs.tiers import BenchmarkDialog
from tt_explorer.window import Viewer
from tt_trace.artifacts import save
from tt_trace.campaigns import status


def test_benchmark_tier_preview(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    host = Viewer(tmp_path)
    monitor = CampaignDialog(host.runs_page)
    dialog = BenchmarkDialog(monitor)
    assert dialog.projected["tier"] == "focus" and dialog.projected["captures"] == 3
    assert dialog.tt_mode.currentText() == "Performance (default)"
    assert "Performance (default)" in dialog.preview.toPlainText()
    assert "source links" in dialog.xla_hint.text()
    dialog.tt_mode.setCurrentIndex(dialog.tt_mode.findData("metadata"))
    assert "repeat backward" in dialog.xla_hint.text()
    assert "Diagnostics (metadata)" in dialog.preview.toPlainText()
    assert not dialog.sweep.isEnabled() and "training" in dialog.mode.currentText()
    dialog.tier.setCurrentIndex(dialog.tier.findData("tune"))
    assert dialog.projected["captures"] == 6
    assert "runs alone" in dialog.preview.toPlainText()
    dialog.mode.setCurrentIndex(dialog.mode.findData("inference"))
    assert dialog.sweep.isEnabled() and dialog.projected["captures"] == 6
    dialog.sweep.setCurrentText("baseline")
    assert dialog.projected["captures"] == 72
    dialog.sweep.setCurrentText("executor")
    assert not dialog.tt_mode.isEnabled()
    assert "both modes" in dialog.xla_hint.text()
    assert "Performance (default)" in dialog.preview.toPlainText()
    assert "Diagnostics (metadata)" in dialog.preview.toPlainText()
    dialog.tier.setCurrentIndex(dialog.tier.findData("full"))
    assert dialog.mode.isHidden()
    assert not dialog.sweep.isEnabled() and dialog.projected["captures"] == 32
    assert dialog.tt_mode.isEnabled()
    assert [s["workers"] for s in dialog.projected["stages"]] == [6, 6, 1, 1]
    dialog.workers.setCurrentIndex(dialog.workers.findData(1))
    assert all(s["workers"] == 1 for s in dialog.projected["stages"])
    for stage in dialog.projected["stages"]:
        for p in stage["profiles"]:
            if p["frontend"] == "xla":
                assert p["tt_mode"] == "metadata"
            else:
                assert "tt_mode" not in p and p["execution"] == "eager"
    dialog.mode.setCurrentIndex(dialog.mode.findData("backward"))
    assert dialog.projected["captures"] == 32
    assert "crank-backward" in dialog.preview.toPlainText()
    dialog.options["fx_fusion"].setCurrentIndex(2)
    assert dialog.projected["captures"] == 48 and dialog.projected["xla_only"]
    dialog.frontend.setCurrentIndex(dialog.frontend.findData("crank"))
    assert dialog.projected["captures"] == 16 and not dialog.projected["settings"]
    assert not hasattr(dialog, "stack") and not dialog.workers.isEnabled()
    assert not dialog.tt_mode.isEnabled() and dialog.execution.isEnabled()
    assert not dialog.tabs.isTabEnabled(dialog.patches_tab)
    assert dialog.tabs.isTabEnabled(dialog.crank_tab)
    assert not dialog.tabs.isTabEnabled(dialog.settings_tab)
    assert not dialog.crank_level.isEnabled()
    dialog.execution.setCurrentText("regional")
    assert dialog.crank_level.isEnabled()
    dialog.crank_level.setCurrentIndex(dialog.crank_level.findData(2))
    assert all(
        p["optimization_level"] == 2 for s in dialog.projected["stages"] for p in s["profiles"]
    )
    args = parser().parse_args(["benchmark", "validate", *dialog.arguments()])
    assert args.crank_optimization_level == 2
    dialog.frontend.setCurrentIndex(dialog.frontend.findData("xla"))
    assert "--crank-optimization-level" not in dialog.arguments()
    assert not dialog.execution.isEnabled() and not hasattr(dialog, "stack")
    assert dialog.projected["captures"] == 32 and dialog.projected["settings"]
    assert "Crank" not in dialog.preview.toPlainText()
    assert dialog.tabs.isTabEnabled(dialog.patches_tab)
    dialog.frontend.setCurrentIndex(dialog.frontend.findData("crank"))
    dialog.tier.setCurrentIndex(dialog.tier.findData("focus"))
    assert dialog.projected["frontend"] == "xla" and dialog.projected["captures"] == 6
    assert dialog.run.isEnabled()
    dialog.close()
    monitor.close()
    host.close()
    app.processEvents()


def test_monitor_reads_cli_campaign(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    host = Viewer(tmp_path)
    dialog = CampaignDialog(host.runs_page)
    assert dialog.choice.count() == 0
    path = tmp_path / "search.json"
    save(
        path,
        {
            "version": 1,
            "name": "Search",
            "stages": [
                {
                    "id": "base",
                    "config": {
                        "version": 1,
                        "profiles": [{"version": 1, "experiment": "tiny_mlp"}],
                    },
                }
            ],
        },
    )
    folder = create(path, tmp_path, allow_dirty=True)
    state = status(folder)
    state["stages"][0]["resources"] = {
        "active": 2,
        "workers": 8,
        "queued": 4,
        "ram_target": 80,
        "used_bytes": 18 * 2**30,
        "total_bytes": 32 * 2**30,
        "peak_used_bytes": 20 * 2**30,
        "available_bytes": 14 * 2**30,
        "reason": "Waiting for stable RAM",
        "wait_s": 12,
    }
    state["stages"][0]["models"] = {
        "tiny_mlp": {
            "status": "passed",
            "peak_host_rss_bytes": 2**29,
            "reservation_gib": 1,
            "compilation": {"jit_hits": 8, "jit_requests": 10},
        },
        "legacy": {"status": "passed", "peak_host_rss_bytes": 2**30},
    }
    save(folder / "campaign.json", state)
    dialog.refresh()
    assert dialog.choice.currentData() == folder.name
    assert dialog.stages.currentItem().text(0) == "base"
    assert "2/8 workers" in dialog.resources.text()
    assert "18.0 / 32.0 GiB" in dialog.resources.text()
    assert "Waiting for stable RAM (12s)" in dialog.resources.text()
    assert dialog.workers.topLevelItem(0).text(3) == "0.50 / 1.00"
    assert dialog.workers.topLevelItem(1).text(3) == "1.00 / —"
    assert "JIT 8/10 hits" in dialog.workers.topLevelItem(0).text(4)
    assert dialog.actions["resume"].isEnabled()
    dialog.close()
    assert status(folder)["status"] == "queued"
    host.close()
    app.processEvents()


def test_isolated_benchmark_uses_explicit_cli_selection(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    host = Viewer(tmp_path)
    monitor = CampaignDialog(host.runs_page)
    monitor.dirty.setChecked(True)
    assert not monitor.revision.isEnabled()
    monitor.dirty.setChecked(False)
    assert monitor.revision.isEnabled()
    dialog = BenchmarkDialog(monitor)
    dialog.tier.setCurrentIndex(dialog.tier.findData("full"))
    dialog.frontend.setCurrentIndex(dialog.frontend.findData("xla"))
    dialog.options["fx_fusion"].setCurrentIndex(dialog.options["fx_fusion"].findData(False))
    dialog.overlap.setChecked(True)
    dialog.async_reports.setChecked(True)
    assert dialog.projected["overlap"]["async_reports"]
    assert dialog.projected["overlap"]["workers"] == 6
    assert dialog.run.isEnabled() and "Local preview" in dialog.preview.toPlainText()
    args = parser().parse_args(["benchmark", "validate", *dialog.arguments(), "--isolated"])
    assert args.isolated and args.frontend == "xla" and args.mode == "both"
    assert args.overlap and args.async_reports
    assert args.fx_fusion is False and args.crank_execution is None
    launched = []
    monitor.invoke = lambda command, done: launched.append(command)
    monitor.revision.setText("HEAD~1")
    monitor.launch_isolated("benchmark", dialog.arguments())
    assert launched[0][:3] == ["benchmark", "validate", "full"]
    assert launched[0][-3:] == ["--isolated", "--revision", "HEAD~1"]
    dialog.close()
    monitor.close()
    host.close()
    app.processEvents()
