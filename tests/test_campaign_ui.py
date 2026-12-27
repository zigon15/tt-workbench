from PySide6.QtWidgets import QApplication

from profiler.campaign import create
from tt_explorer.runs.campaigns import CampaignDialog
from tt_explorer.window import Viewer
from tt_trace.artifacts import save
from tt_trace.campaigns import status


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
    assert dialog.workers.topLevelItem(0).text(3) == "0.50 / 1.00"
    assert dialog.workers.topLevelItem(1).text(3) == "1.00 / —"
    assert "JIT 8/10 hits" in dialog.workers.topLevelItem(0).text(4)
    assert dialog.actions["resume"].isEnabled()
    dialog.close()
    assert status(folder)["status"] == "queued"
    host.close()
    app.processEvents()
