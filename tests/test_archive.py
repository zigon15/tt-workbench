import json
from datetime import UTC, datetime, timedelta

import pytest

from profiler.cli import main
from tt_trace.archive import archive_runs, plan_archive
from tt_trace.artifacts import load, save, suite_lock
from tt_trace.cleanup import cleanup_report
from tt_trace.retention import review, superseded


def capture(path, name, **extra):
    for directory in ("inputs", "tensors", "reports", "traces"):
        (path / directory).mkdir(parents=True, exist_ok=True)
    for file in (
        "inputs/fixture.pt",
        "inputs/eager.pt",
        "tensors/0_forward.pt",
        "traces/host.json",
    ):
        (path / file).write_bytes(b"0" * 16384)
    save(path / "reports/events.json", [])
    save(path / "reports/associations.json", [])
    save(path / "reports/comparison.json", {"pass": True, "tensors": []})
    save(
        path / "manifest.json",
        {
            "format": 2,
            "run_id": name,
            "backend": "cpu",
            "experiment": "tiny_mlp",
            "status": "completed",
            "numeric_pass": True,
            **extra,
        },
    )
    return path


def test_archive_cli_defaults_to_dry_run(tmp_path, capsys):
    a, b = [capture(tmp_path / "single" / n, n) for n in ("first", "second")]
    cmd = ["archive", "--output", str(tmp_path), "first", "second"]
    assert main(cmd) == 0 and "Preview only" in capsys.readouterr().out
    assert main([*cmd, "--dry-run"]) == 0
    assert (a / "inputs/eager.pt").exists()
    assert main([*cmd, "--yes"]) == 0
    for p in (a, b):
        assert (p / "inputs/fixture.pt").exists()
        assert not (p / "inputs/eager.pt").exists()
        assert not (p / "tensors/0_forward.pt").exists()
        assert load(p / "reports/comparison.json")["pass"]
        assert load(p / "manifest.json")["archive"]["state"] == "complete"
    assert main([*cmd, "--yes"]) == 0
    assert main(["replay", str(a)]) == 1
    assert main(["compare", str(a), str(b)]) == 1
    assert "archived" in capsys.readouterr().err.lower()


def test_archive_suite_attempts_and_variants(tmp_path):
    suite = tmp_path / "suites" / "trial"
    old = capture(suite / "models/tiny_mlp--a", "trial:tiny_mlp--a", variant="a")
    other = capture(suite / "models/tiny_mlp--b", "trial:tiny_mlp--b", variant="b")
    recent = capture(
        suite / "reruns/test/models/tiny_mlp--a", "trial:tiny_mlp--a@test", variant="a"
    )
    save(
        suite / "reruns/test/suite.json", {"suite_id": "trial", "version": 1, "status": "completed"}
    )
    state = {
        "suite_id": "trial",
        "version": 1,
        "status": "completed",
        "models": {
            "tiny_mlp--a": {
                "status": "passed",
                "rerun_id": "test",
                "previous": [{"status": "passed"}],
            },
            "tiny_mlp--b": {"status": "passed"},
        },
    }
    save(suite / "suite.json", state)
    save(suite / "configuration.json", {"profiles": []})
    cmd = ["archive", "--output", str(tmp_path), "trial", "--yes"]
    with suite_lock(suite):
        assert main(cmd) == 1
    assert plan_archive(tmp_path, ["trial:tiny_mlp--a@test"]).captures[0].path == recent
    assert plan_archive(tmp_path, ["trial:tiny_mlp--a"]).captures[0].path == old
    assert main([*cmd, "--previous-only"]) == 0
    assert "archive" in load(old / "manifest.json")
    assert "archive" not in load(recent / "manifest.json")
    assert main([*cmd, "--models", "tiny_mlp--a"]) == 0
    assert "archive" in load(recent / "manifest.json")
    assert "archive" not in load(other / "manifest.json")
    assert main(cmd) == 0
    assert "archive" in load(other / "manifest.json")
    assert load(suite / "suite.json") == state


def test_protect_active_stale_and_linked_targets(tmp_path):
    path = capture(tmp_path / "single/first", "first")
    second = capture(tmp_path / "single/second", "second", status="running")
    for ids in (["first", "second"], [".."], [str(path)]):
        with pytest.raises(ValueError):
            plan_archive(tmp_path, ids)
    raw = path / "traces/host.json"
    plan = plan_archive(tmp_path, ["first"])
    raw.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        archive_runs(plan)
    raw.unlink()
    raw.symlink_to(second / "traces/host.json")
    with pytest.raises(ValueError, match="linked"):
        plan_archive(tmp_path, ["first"])
    assert (second / "traces/host.json").is_file()
    assert (path / "tensors/0_forward.pt").exists()


def test_retention_requires_newer_matching_success(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

    def add(name, days, span, **changes):
        date = datetime.now(UTC) - timedelta(days=days)
        fields = {
            "fixture_sha256": "same",
            "model_sha256": "m",
            "fallbacks": [],
            "backward": "none",
            "provenance": {"started_at": date.isoformat()},
            "backend": "ttsim",
            "benchmark": {"summary": {"step": {"span_cycles": {"median": span}}}},
        }
        return capture(tmp_path / "single" / name, name, **{**fields, **changes})

    older = add("older", 10, 100)
    add("mismatch", 2, 40, numeric_pass=False)
    add("different", 1, 40, fixture_sha256="other")
    add("fallback", 1, 50, fallbacks=["conv"])
    add("partial", 1, None)
    add("close", 2, 98)
    assert not list(superseded(tmp_path))
    add("winner", 1, 80)
    assert [r[0] for r in superseded(tmp_path)] == ["older"]
    assert not list(superseded(tmp_path, keep=["older"]))
    settings = tmp_path / "config/TT Workbench/Trace Explorer.conf"
    settings.parent.mkdir(parents=True)
    settings.write_text("[General]\nbaseline=older\n")
    assert not list(superseded(tmp_path))
    settings.unlink()
    assert main(["archive", "--output", str(tmp_path), "--superseded", "--yes"]) == 0
    assert load(older / "manifest.json")["archive"]
    assert not list(superseded(tmp_path))


def test_history_retention_review(tmp_path, monkeypatch, capsys):
    from tt_trace import retention

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(retention, "WORKSPACE", tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/checks.md").write_text("Promoted from `abcd1234`.")
    now = datetime.now(UTC)

    def add(name, age, purpose="verification", build="stack", **changes):
        return capture(
            tmp_path / "single" / name,
            name,
            **{
                "provenance": {
                    "purpose": purpose,
                    "build_id": build,
                    "started_at": (now - timedelta(days=age)).isoformat(),
                },
                "fixture_sha256": "fixture",
                "model_sha256": "model",
                "eager_sha256": "cpu",
                "fallbacks": [],
                "backward": "native",
                "training_quality": "pass",
                "backend": "ttsim",
                "device_timing": False,
                **changes,
            },
        )

    older = add("older", 10)
    add("winner", 2)
    add("recent", 4)
    add("different", 12, build="changed")
    add("mismatch", 13, numeric_pass=False)
    add("training", 14, training_quality="fail")
    add("control", 15)
    add("pinned", 16)
    add("published_abcd1234", 17)
    add("referenced", 18)
    add("newer", 1, reference_id="referenced")
    add("running", 21, status="running")
    add("performance", 22, "benchmark")
    add("fallback", 22, fallbacks=["add"])
    trial = add("trial", 12, "candidate")
    add("debug", 13, "diagnostic")
    for name, age, span in (("fastest", 15, 50), ("redundant", 12, 100), ("current", 10, 80)):
        add(
            name,
            age,
            device_timing=True,
            benchmark={
                "summary": {"step": {"span_cycles": {"median": span, "steps": 1, "covered": 1}}}
            },
        )
    save(tmp_path / "single/performance/history-purpose.json", "verification")
    (tmp_path / "campaigns").mkdir()
    save(tmp_path / "campaigns/selections.json", {"group": {"preferred": "pinned"}})
    assert {run for run, _, _ in review(tmp_path)} == {"older", "trial", "debug", "redundant"}
    assert {run for run, _, _ in review(tmp_path, keep=["older"])} == {
        "trial",
        "debug",
        "redundant",
    }
    cmd = ["archive", "--output", str(tmp_path), "--review"]
    assert main(cmd) == 0
    assert "newer matching check newer" in capsys.readouterr().out
    assert main([*cmd, "--yes"]) == 1
    assert main([*cmd, "--yes", "pinned"]) == 1
    assert main([*cmd, "--yes", "trial"]) == 1
    assert (trial / "inputs/eager.pt").exists()
    assert (older / "inputs/eager.pt").exists()
    assert main([*cmd, "--yes", "older"]) == 0
    assert main([*cmd, "--yes", "--resolved", "trial"]) == 0
    assert load(older / "manifest.json")["archive"]["state"] == "complete"
    assert load(trial / "manifest.json")["archive"]["state"] == "complete"
    assert not (tmp_path / "single/debug/reports/measurements.zip").exists()

    assert main([*cmd, "--explain", "--yes"]) == 1
    assert main([*cmd, "--explain", "debug"]) == 1
    capsys.readouterr()
    assert main([*cmd, "--explain", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    rows = {row["id"]: row for row in report["captures"]}
    assert {k for k, v in rows.items() if v["decision"] == "Eligible"} == {
        k for k, _, _ in review(tmp_path)
    }
    assert (
        report["totals"]["Eligible"]["removable_bytes"]
        == plan_archive(tmp_path, ["debug", "redundant"]).removable
    )
    assert "documented evidence" in rows["published_abcd1234"]["reasons"]
    assert "leaderboard pin" in rows["pinned"]["reasons"]
    assert "changed category" in rows["performance"]["reasons"]
    assert "fastest matching timing" in rows["fastest"]["reasons"]
    assert "newest matching timing" in rows["current"]["reasons"]
    assert "gradient quality" in rows["training"]["reasons"]
    assert rows["running"]["size_bytes"] is None
    assert rows["older"]["decision"] == "Archived"
    assert rows["trial"]["removable_bytes"] == 0
    assert (tmp_path / "single/debug/inputs/eager.pt").exists()


def test_cleanup_reports_previous_and_abandoned_attempts_without_selecting_them(tmp_path):
    suite = tmp_path / "suites/old"
    batch = suite / "reruns/new"
    info = {"purpose": "candidate", "build_id": "build", "reservation_gib": 2}
    fields = {
        "backend": "ttsim",
        "backward": "none",
        "fallbacks": [],
        "fixture_sha256": "fixture",
        "model_sha256": "model",
        "eager_sha256": "cpu",
        "peak_host_rss_bytes": 3 * 2**30,
    }

    def add(folder, name, age, **changes):
        start = (datetime.now(UTC) - timedelta(days=age)).isoformat()
        return capture(folder, name, provenance={**info, "started_at": start}, **fields, **changes)

    old = add(suite / "models/mlp", "old:mlp", 10, status="failed", cancelled=True)
    add(batch / "models/mlp", "old:mlp@new", 9)
    add(suite / "models/other", "old:other", 10)
    broken = add(suite / "models/missing", "old:missing", 10, status="failed")
    (broken / "reports/events.json").unlink()
    save(batch / "suite.json", {"status": "completed", "version": 1, "suite_id": "old"})
    state = {
        "version": 1,
        "suite_id": "old",
        "status": "cancelled",
        "provenance": info,
        "models": {
            "mlp": {"status": "passed", "rerun_id": "new", "previous": [{"status": "cancelled"}]},
            "other": {"status": "passed"},
            "missing": {"status": "cancelled"},
        },
    }
    save(suite / "suite.json", state)
    report = cleanup_report(tmp_path)
    rows = {r["id"]: r for r in report["captures"]}
    assert len(rows) == 4
    assert rows["old:mlp"]["previous"] and rows["old:mlp"]["rss_overrun"]
    assert "newer passing match old:mlp@new" in rows["old:mlp"]["notes"]
    assert rows["old:mlp"]["decision"] == rows["old:other"]["decision"] == "Inspect"
    assert rows["old:missing"]["decision"] == "Unavailable"
    assert rows["old:missing"]["removable_bytes"] is None
    assert "Eligible" not in report["totals"]
    assert not list(review(tmp_path, days=0))
    assert (
        main(["archive", "--output", str(tmp_path), "--review", "--yes", "--resolved", "old:mlp"])
        == 1
    )
    assert (old / "tensors/0_forward.pt").exists()
    assert "Inspect" not in cleanup_report(tmp_path, keep=["old:mlp"])["totals"]
    state["provenance"]["purpose"] = "benchmark"
    save(suite / "suite.json", state)
    assert "Inspect" not in cleanup_report(tmp_path)["totals"]


def test_storage_review_shows_patch_outcomes_and_cross_store_references(tmp_path, monkeypatch):
    from tt_trace import cleanup, retention

    monkeypatch.setattr(cleanup, "WORKSPACE", tmp_path)
    monkeypatch.setattr(retention, "WORKSPACE", tmp_path)
    (tmp_path / ".tt-workbench").write_text("main\n")
    (tmp_path / "patches/archive/performance/old-trial").mkdir(parents=True)
    (tmp_path / "patches/fixes/now-standard").mkdir(parents=True)
    runs = tmp_path / "output/runs"
    info = {"performance_patches": {"sets": ["old-trial", "now-standard"]}}
    capture(runs / "single/example", "example", provenance=info)
    capture(tmp_path / "output/experiments/single/linked", "linked", reference_id="example")
    (row,) = cleanup_report(runs)["captures"]
    assert row["decision"] == "Keep"
    assert "retired patch: old-trial" in row["notes"]
    assert "promoted fix: now-standard" in row["reasons"]
    assert "capture reference" in row["reasons"]
    with pytest.raises(InterruptedError):
        cleanup_report(runs, cancelled=lambda: True)
