import json

import pytest

from profiler import cli, npe
from tt_trace.artifacts import save


def test_npe_cli_defaults_and_scope():
    parser = cli.parser()
    args = parser.parse_args(["npe", "simulate", "example"])
    assert args.cycles == 32 and not args.background
    assert args.step is args.dispatch is None
    args = parser.parse_args(
        [
            "npe",
            "simulate",
            "example",
            "--step",
            "0",
            "--dispatch",
            "2",
            "--cycles",
            "1",
            "--background",
        ]
    )
    assert args.step == 0 and args.dispatch == 2 and args.cycles == 1 and args.background


def test_npe_report_without_installation(tmp_path, monkeypatch, capsys):
    run = tmp_path / "single/trial"
    (run / "inputs").mkdir(parents=True)
    (run / "reports").mkdir()
    save(run / "manifest.json", {"backend": "ttsim", "format": 2})
    save(run / "reports/events.json", [{"id": "e0", "device": 0, "dispatch_id": 2, "step": 0}])
    (run / "inputs/soc_descriptor.yaml").write_text(
        "arch_name: BLACKHOLE\ngrid: {x_size: 17, y_size: 12}\ndram: []\n"
    )
    monkeypatch.setattr(npe, "check", lambda: pytest.fail("report tried to load TT-NPE"))
    assert cli.main(["npe", "report", "trial", "--output", str(tmp_path), "--json"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["completed"] == 0 and result["selected"] == 1
    assert "No matching NoC" in result["dispatches"][0]["error"]
    assert not (run / "cache").exists()
