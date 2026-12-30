import json
import subprocess
import sys

import pytest

from profiler.api import resolve_job
from profiler.cli import main, parser, request_from_args
from profiler.config import resolve
from profiler.optimizations import compiler_options
from profiler.runner import wait_worker
from tt_trace.worker_log import read_worker_log


def test_catalog_has_no_heavy_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from profiler.cli import main
import sys
assert main(["options"]) == 0
assert not {"torch", "PySide6"} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_backend_defaults(tmp_path):
    cpu = resolve(tmp_path, {})
    assert (cpu.experiment, cpu.size, cpu.precision) == ("tiny_cnn", 8, "float32")
    tt = resolve(tmp_path, {"experiment": "resnet18", "backend": "ttsim"})
    assert (tt.size, tt.precision, tt.tt_mode) == (64, "bfloat16", "metadata")
    assert tt.backward == "native"
    training = {"experiment": "resnet18", "backend": "ttsim", "backward": "native"}
    assert tt == resolve(tmp_path, training)
    assert resolve(tmp_path, {**training, "size": 32}).size == 32
    assert tt.timeout is None
    assert resolve(tmp_path, {**training, "backward": "none"}).timeout is None
    assert resolve(tmp_path, {**training, "timeout": 90}).timeout == 90
    assert resolve(tmp_path, {**training, "backend": "cpu"}).timeout is None
    with pytest.raises(ValueError, match="TT-specific"):
        resolve(tmp_path, {"tt_mode": "metadata"})


def test_native_failure_is_reported_without_waiting_for_timeout(tmp_path):
    class Worker:
        returncode = None

        def wait(self, timeout):
            pass

    log = tmp_path / "logs/worker.log"
    log.parent.mkdir()
    log.write_text("LLVM ERROR: OpModel device worker grid does not match\n")
    with pytest.raises(RuntimeError, match="worker grid"):
        wait_worker(Worker(), tmp_path, 1, None, lambda: False, steps=1, training=False)
    assert read_worker_log(tmp_path).error == log.read_text().strip()
    log.write_text("[62501] ERROR: UnsupportedFunctionality: noc_cmd_ctrl\n")
    assert "UnsupportedFunctionality" in read_worker_log(tmp_path).error


@pytest.mark.parametrize(
    "fatal",
    [
        "Fatal Python error: Floating point exception",
        "Fatal Python error: Segmentation fault",
        "python: /lib/SingletonDeviceContext.cpp:131: ~Context(): Assertion `closed' failed.",
    ],
)
def test_native_crash_stops_unlimited_worker(tmp_path, fatal):
    class Worker:
        returncode = None
        waited = False

        def wait(self, timeout):
            assert not self.waited
            self.waited = True

    log = tmp_path / "logs/worker.log"
    log.parent.mkdir()
    log.write_text("critical | TT_FATAL: rejected layout\n" + fatal + "\n")
    with pytest.raises(RuntimeError) as caught:
        wait_worker(Worker(), tmp_path, None, None, lambda: False, steps=1, training=False)
    assert str(caught.value) == fatal
    assert read_worker_log(tmp_path).error == fatal
    log.write_text("ValueError: invalid shard grid\n" + fatal + "\n")
    assert read_worker_log(tmp_path).error == "ValueError: invalid shard grid"


def test_terminal_failure_ignores_recovered_compiler_errors(tmp_path):
    log = tmp_path / "logs/worker.log"
    log.parent.mkdir()
    log.write_text(
        "Skipping host-side CQ initialization for mock devices\n"
        "critical | TT_FATAL: Physical shard shape (8, 32)\n"
        "Skipping fabric teardown for mock/emule devices\n"
    )
    assert read_worker_log(tmp_path).error is None
    log.write_text(
        log.read_text()
        + "critical | TT_FATAL: previous diagnostic\n"
        + "critical | TT_FATAL: Physical shard shape (1, 64)\n"
        + "RuntimeError: Bad StatusOr access: INTERNAL: Error code: 13\n"
    )
    assert read_worker_log(tmp_path).error == "TT_FATAL: Physical shard shape (1, 64)"
    log.write_text(log.read_text() + "ValueError: specific Python failure\n")
    assert read_worker_log(tmp_path).error == "ValueError: specific Python failure"


@pytest.mark.parametrize("training, code", [(True, 0), (False, 0), (True, 1)])
def test_progress_counts_only_finished_phases(tmp_path, training, code):
    class Worker:
        returncode = code

        def wait(self, timeout):
            return self.returncode

    log = tmp_path / "logs/worker.log"
    log.parent.mkdir()
    phases = ["forward", "backward"] if training else ["forward"]
    lines = [f"step={step} phase={phase}\n" for step in range(2) for phase in phases]
    log.write_text("Compiling…\n" + "".join(lines))
    events = []
    wait_worker(
        Worker(),
        tmp_path,
        1,
        events.append,
        lambda: False,
        steps=2,
        training=training,
    )
    assert [e.completed for e in events] == list(range(len(lines) + int(code == 0)))
    assert all(e.total == len(lines) for e in events)
    assert [(e.step, e.phase) for e in events if e.phase] == [
        (step, phase) for step in range(2) for phase in phases
    ]


def test_compiler_routing(tmp_path):
    args = parser().parse_args(
        [
            "run",
            "--backend",
            "ttsim",
            "--optimization-level",
            "0",
            "--no-fx-fusion",
            "--math-fidelity",
            "hifi3",
            "--no-fp32-acc",
        ]
    )
    fx, pjrt = compiler_options(resolve(tmp_path, vars(args)).optimizations)
    assert fx == {"tt_enable_torch_fx_fusion_pass": False}
    assert pjrt == {
        "optimization_level": "0",
        "math_fidelity": "hifi3",
        "fp32_dest_acc_en": "false",
    }
    assert compiler_options({}) == ({}, {})
    with pytest.raises(ValueError, match="TT-specific"):
        resolve(tmp_path, {"optimization_level": 0})
    with pytest.raises(ValueError, match="constant evaluation"):
        resolve(tmp_path, {"backend": "ttsim", "const_eval": False, "const_eval_cpu": True})


def test_compiler_guidance_is_shared_with_cli(capsys, monkeypatch):
    # Keep argparse from wrapping hyphenated names such as TT-Sim across lines.
    monkeypatch.setenv("COLUMNS", "240")
    assert main(["options"]) == 0
    options = json.loads(capsys.readouterr().out)["optimizations"]
    with pytest.raises(SystemExit) as result:
        parser().parse_args(["run", "--help"])
    assert result.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for option in options.values():
        prefix = "Experimental. " if option["experimental"] else ""
        assert prefix + " ".join(option["help"].split()) in help_text
        for detail in (option["recommendation"], option["tradeoff"]):
            if detail:
                assert detail in help_text


def test_json_capture_and_preset(tmp_path, capsys):
    assert main(["options"]) == 0
    catalog = json.loads(capsys.readouterr().out)
    assert not catalog["models"]["resnet18"]["forward_only"]
    assert catalog["models"]["resnet18"]["backward_paths"] == ["native", "none"]
    assert catalog["optimizations"]["optimization_level"]["choices"] == [0, 1, 2]
    path = tmp_path / "preset.json"
    path.write_text(json.dumps({"version": 1, "name": "test", "steps": 3, "backward": "none"}))
    assert (
        main(
            [
                "run",
                "--purpose",
                "verification",
                "--allow-dirty",
                "--config",
                str(path),
                "--json",
                "--steps",
                "1",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    run = next((tmp_path / "single").iterdir())
    assert {"event": "run", "path": str(run)} in messages
    assert messages[-1]["event"] == "report" and messages[-1]["numeric_pass"]
    assert any(m.get("message") == "step=0 phase=forward" for m in messages)
    saved = json.loads((run / "manifest.json").read_text())
    assert saved["name"] == "test" and saved["measured_steps"] == 1
    assert saved["provenance"]["purpose"] == "verification"
    assert "profile" not in saved and "steps" not in saved
    assert not (run / "inputs/profile.json").exists()
    assert not (run / "provenance.json").exists()
    assert (
        main(
            [
                "run",
                "--purpose",
                "verification",
                "--allow-dirty",
                "--config",
                str(run / "manifest.json"),
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert len(list((tmp_path / "single").iterdir())) == 2


@pytest.mark.parametrize(
    "bad",
    [{"noc": 1}, {"version": 2}, {"size": "8"}, {"unrecognized": 2}, {"steps": 0}, {"atol": -1}],
)
def test_invalid_config(tmp_path, bad):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"version": 1, **bad}))
    assert (
        main(["run", "--purpose", "diagnostic", "--config", str(path), "--output", str(tmp_path)])
        == 1
    )
    assert list(tmp_path.iterdir()) == [path]


def test_cli_merges_flags_before_resolving_each_profile(tmp_path):
    path = tmp_path / "preset.json"
    profile = {"version": 1, "experiment": "tiny_mlp", "steps": 0}
    suite = {"version": 1, "profiles": [profile]}
    for command, data in (("run", profile), ("suite", suite)):
        path.write_text(json.dumps(data))
        args = parser().parse_args([command, "--config", str(path), "--steps", "3"])
        assert resolve_job(request_from_args(args)).profiles[0].steps == 3

    # A suite cannot silently change a single-run command into a batch.
    assert (
        main(["run", "--purpose", "diagnostic", "--config", str(path), "--output", str(tmp_path)])
        == 1
    )
    profile.pop("version")
    path.write_text(json.dumps(suite))
    assert (
        main(
            [
                "suite",
                "--purpose",
                "diagnostic",
                "--config",
                str(path),
                "--steps",
                "1",
                "--output",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert list(tmp_path.iterdir()) == [path]
