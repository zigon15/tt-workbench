"""History migration uses only metadata, including for archived captures."""

import json
from types import SimpleNamespace

import pytest

from profiler.cli import main, parser, request_from_args
from profiler.jobs import capture_context
from tt_trace.artifacts import load, save
from tt_trace.history import classify_many, read_entry


def capture(store, name, **values):
    path = store / "single" / name
    path.mkdir(parents=True)
    save(
        path / "manifest.json",
        {
            "format": 2,
            "run_id": name,
            "experiment": "tiny_mlp",
            "backend": "ttsim",
            "status": "completed",
            **values,
        },
    )
    return path


def test_legacy_preview_and_manual_overrides(tmp_path, capsys):
    perf = capture(tmp_path, "perf", provenance={"tier": "tune"})
    check = capture(tmp_path, "check", device_timing=False)
    capture(tmp_path, "probe", device_timing=False, probe_batchnorm="*")
    capture(tmp_path, "trial", provenance={"performance_patches": {"sets": ["trial"]}})
    capture(tmp_path, "legacy")
    capture(tmp_path, "busy", status="running", device_timing=False)
    capture(tmp_path, "labelled", provenance={"purpose": "verification"})
    before = (check / "manifest.json").read_bytes()
    args = ["history", "--output", str(tmp_path), "--json"]
    assert main([*args, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert {r["id"]: r["category"] for r in preview["changes"]} == {
        "perf": "Performance",
        "trial": "Experiments",
        "probe": "Diagnostics",
        "check": "Verification",
    }
    assert not list(tmp_path.rglob("history-purpose.json"))
    assert main([*args, "--apply"]) == 0
    assert load(perf / "history-purpose.json") == "benchmark"
    assert main([*args, "--apply", "check", "perf", "--purpose", "diagnostic"]) == 0
    assert read_entry(check).purpose == read_entry(perf).purpose == "diagnostic"
    assert main([*args, "--apply", "check", "--automatic"]) == 0
    assert read_entry(check).purpose == "verification"
    assert (check / "manifest.json").read_bytes() == before
    assert main([*args, "--apply", "busy", "check", "--purpose", "experiment"]) == 1
    assert not (check / "history-purpose.json").exists()
    assert main([*args, "--apply", "--purpose", "verification"]) == 1


def test_reject_stale_and_linked_classification(tmp_path):
    path = capture(tmp_path, "one")
    entry = read_entry(path)
    assert entry.override is None
    classify_many(tmp_path, [(entry, "verification")])
    with pytest.raises(ValueError, match="changed"):
        classify_many(tmp_path, [(entry, "performance")])
    marker = path / "history-purpose.json"
    marker.unlink()
    marker.symlink_to(path / "manifest.json")
    with pytest.raises(ValueError, match="Linked"):
        classify_many(tmp_path, [(entry, None)])


def test_record_purposes_and_retry(tmp_path):
    def context(*, suite=None, purpose=None, rerun=None, **options):
        p = SimpleNamespace(**{"backend": "ttsim", "device_timing": False, **options})
        return capture_context(tmp_path, {}, suite, None, purpose, profiles=[p], rerun=rerun)[
            "purpose"
        ]

    assert context() == "verification"
    assert context(device_timing=True) == "diagnostic"
    tier = SimpleNamespace(spec={"tier": "focus"}, folder=tmp_path)
    timed = SimpleNamespace(backend="ttsim", device_timing=True)
    assert capture_context(tmp_path, {}, None, tier, profiles=[timed])["purpose"] == "benchmark"
    assert context(probe_relu="*") == "diagnostic"
    assert context(suite={"performance_patches": ["trial"]}) == "candidate"
    assert context(purpose="performance", device_timing=True) == "benchmark"
    with pytest.raises(ValueError, match="timed"):
        context(purpose="performance")
    with pytest.raises(ValueError, match="diagnostic"):
        context(purpose="performance", probe_batchnorm="*", device_timing=True)
    path = tmp_path / "suites/first"
    path.mkdir(parents=True)
    save(path / "suite.json", {"provenance": {"purpose": "verification"}})
    assert context(suite={"retry_of": "first"}, device_timing=True) == "verification"
    assert context(rerun=path, device_timing=True) == "verification"
    for name, expected in (
        ("performance", "benchmark"),
        ("experiment", "candidate"),
        ("verification", "verification"),
    ):
        assert parser().parse_args(["run", "tiny_mlp", "--purpose", name]).purpose == expected


@pytest.mark.parametrize(
    "command",
    [
        ["run", "tiny_mlp"],
        ["run", "--config", "-"],
        ["suite", "--models", "tiny_mlp", "--experiment"],
        ["suite", "--confirm", "old-screen"],
        ["suite", "--config", "preset.json", "--revision", "main"],
        ["run", "--backend", "ttsim", "--isolated"],
        ["suite", "--models", "tiny_mlp", "--snapshot", "old"],
    ],
)
def test_new_cli_captures_require_purpose_before_setup(command, tmp_path, capsys):
    assert main(["--output", str(tmp_path), *command]) == 1
    assert "requires --purpose" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("command", [["run", "tiny_mlp"], ["suite", "--models", "tiny_mlp"]])
@pytest.mark.parametrize("flags", [[], ["--no-noc"], ["--capture-mode", "benchmark"]])
def test_performance_defaults(command, flags):
    args = parser().parse_args([*command, "--backend", "ttsim", "--purpose", "performance", *flags])
    data = request_from_args(args)
    profile = data["profiles"][0] if args.command == "suite" else data
    assert profile["device_timing"] and not profile["noc"]
    assert (profile["warmup"], profile["steps"]) == (0, 1)


def test_explicit_full_capture():
    command = ["run", "tiny_mlp", "--backend", "ttsim", "--purpose", "performance"]
    args = parser().parse_args(
        [*command, "--capture-mode", "full", "--warmup", "1", "--steps", "3"]
    )
    profile = request_from_args(args)
    assert profile["device_timing"] and profile["noc"]
    assert (profile["warmup"], profile["steps"]) == (1, 3)


@pytest.mark.parametrize("flag", ["--retry", "--rerun"])
def test_cli_cannot_relabel_retries(flag, tmp_path, capsys):
    assert main(["suite", flag, "old", "--purpose", "verification", "--output", str(tmp_path)]) == 1
    assert "inherit" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
