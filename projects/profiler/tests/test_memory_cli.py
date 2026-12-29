import json
from zipfile import ZipFile

from profiler import cli
from tt_trace.artifacts import save


def test_saved_memory_report(tmp_path, capsys):
    for folder in ("reports", "traces/metal", "inputs"):
        (tmp_path / folder).mkdir(parents=True)
    save(tmp_path / "manifest.json", {"backend": "ttsim", "format": 2, "archive": {"version": 1}})
    save(tmp_path / "reports/events.json", [{"id": "e0", "device": 0, "step": 0, "dispatch_id": 8}])
    (tmp_path / "inputs/soc_descriptor.yaml").write_text(
        "arch_name: BLACKHOLE\ngrid: {x_size: 2, y_size: 1}\ndram: [[0-0]]\n"
        "functional_workers: [1-0]\nworker_l1_size: 128\ndram_bank_size: 8192\n"
    )
    with ZipFile(tmp_path / "reports/measurements.zip", "w") as z:
        z.writestr("measurements.json", '{"version":1}')
    cmd = ["memory", str(tmp_path), "--dispatch", "8", "--json"]
    assert cli.main(cmd) == 2
    assert json.loads(capsys.readouterr().out)["located"] == 0
    (tmp_path / "traces/metal/memory.jsonl").write_text(
        json.dumps(
            {
                "version": 1,
                "mesh": 1,
                "device": 0,
                "dispatch_id": 8,
                "l1": [[1, 0, 16, 48, 0]],
                "dram": [[0, 0, 2048]],
            }
        )
    )
    assert cli.main(cmd) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["selected"] == data["located"] == 1
    assert [r["occupancy_pct"] for r in data["dispatches"][0]["occupancy"]] == [50, 25]
