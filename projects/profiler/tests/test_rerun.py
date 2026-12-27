"""Appending suite attempts must preserve every existing capture and its identity."""

import threading

import pytest

from profiler import jobs, scheduler
from profiler.api import Cancellation, SuiteRerun, resolve_job, run_profile
from profiler.capture import manifest
from profiler.cli import main
from tt_trace.artifacts import load, model_path, resolve_run, save, suite_lock, suite_profile


@pytest.fixture
def suite(tmp_path, monkeypatch):
    revision = {"commit": "a" * 40, "dirty": False}
    monkeypatch.setattr(
        jobs, "inspect_sources", lambda *a, **kw: ({"workbench": revision.copy()}, {})
    )
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 32)
    outcomes = {"tiny_cnn": 1, "tiny_mlp": 2}

    def capture(profile, notify, cancelled, *, run, provenance, tracy):
        code = outcomes.get(profile.experiment, 0)
        data = manifest(run, profile, provenance)
        data.update(status="failed" if code == 1 else "completed", numeric_pass=code == 0)
        save(run / "manifest.json", data)
        return code

    monkeypatch.setattr(scheduler, "capture", capture)
    config = {
        "version": 1,
        "name": "Compiler comparison",
        "baseline": "older",
        "workers": 2,
        "profiles": [
            {"version": 1, "experiment": "tiny_cnn", "seed": 0, "backward": "matmul"},
            {"version": 1, "experiment": "tiny_mlp", "seed": 33, "steps": 3},
            {"version": 1, "experiment": "residual_cnn", "precision": "bfloat16"},
        ],
    }
    result = run_profile(config, output=tmp_path)
    assert result.code == 1
    revision["commit"] = "b" * 40
    outcomes.clear()
    return result.path, outcomes


def test_append_selected_models_and_resolve_every_attempt(suite, tmp_path, monkeypatch):
    path, outcomes = suite
    original = load(path / "suite.json")
    preset = (path / "configuration.json").read_bytes()
    manifests = {p: p.read_bytes() for p in path.glob("models/*/manifest.json")}
    builds = []
    prepare = jobs.prepare_stack
    capture = scheduler.capture
    ready = threading.Barrier(2)

    def build(folder, profiles, *args):
        builds.append(folder)
        return prepare(folder, profiles, *args)

    def concurrent(*args, **kwargs):
        assert load(path / "suite.json") == original
        with pytest.raises(ValueError, match="Another operation"):
            run_profile(SuiteRerun(path.name, ("tiny_cnn",)), output=tmp_path)
        ready.wait(5)
        return capture(*args, **kwargs)

    monkeypatch.setattr(jobs, "prepare_stack", build)
    monkeypatch.setattr(scheduler, "capture", concurrent)
    args = ["suite", "--output", str(tmp_path), "--rerun", path.name, "--models"]
    assert main([*args, "tiny_cnn", "tiny_mlp"]) == 0
    assert len(builds) == 1 and builds[0].parent == path / "reruns"
    assert list((tmp_path / "suites").iterdir()) == [path]
    assert not (tmp_path / "single").exists()
    assert (path / "configuration.json").read_bytes() == preset
    assert all(p.read_bytes() == contents for p, contents in manifests.items())
    current = load(path / "suite.json")
    assert current["status"] == "completed" and current["mixed_revisions"]
    for key in ("name", "suite_id", "baseline", "provenance"):
        assert current[key] == original[key]
    assert current["models"]["residual_cnn"] == original["models"]["residual_cnn"]
    for name in ("tiny_cnn", "tiny_mlp"):
        job = current["models"][name]
        prior = original["models"][name]
        assert job["previous"] == [prior]
        assert resolve_run(tmp_path, prior["run_id"]) == path / "models" / name
        run = resolve_run(tmp_path, job["run_id"])
        assert run == builds[0] / "models" / name
        assert run == model_path(path, name, job)
        meta = load(run / "manifest.json")
        assert meta["run_id"] == job["run_id"]
        assert meta["provenance"]["attempt"] == 2
        assert meta["provenance"]["suite_id"] == path.name
        assert meta["provenance"]["repositories"]["workbench"]["commit"] == "b" * 40
        assert resolve_job(meta) == resolve_job(load(path / "models" / name / "manifest.json"))

    monkeypatch.setattr(scheduler, "capture", capture)
    outcomes["tiny_cnn"] = 2
    updates = []
    result = run_profile(
        SuiteRerun(path.name, ("tiny_cnn",)), output=tmp_path, on_progress=updates.append
    )
    assert result.path == path and result.code == 2
    assert updates[0].path == path and updates[0].models == ("tiny_cnn",)
    assert updates[-1].path == path and updates[-1].status == "mismatch"
    latest = load(path / "suite.json")["models"]["tiny_cnn"]
    assert latest["attempt"] == 3
    assert [p["status"] for p in latest["previous"]] == ["failed", "passed"]
    assert all("previous" not in p for p in latest["previous"])
    assert [p["experiment"] for p in suite_profile(path, retry=True)["profiles"]] == ["tiny_cnn"]
    outcomes.clear()
    assert main([*args, "residual_cnn"]) == 0
    final = load(path / "suite.json")
    assert final["status"] == "mismatch" and not final["mixed_revisions"]


def test_preserve_results_when_no_capture_started(suite, tmp_path, monkeypatch):
    path, _ = suite
    original = load(path / "suite.json")
    request = SuiteRerun(path.name, ("tiny_cnn",))
    token = Cancellation()
    token.cancel()
    assert run_profile(request, output=tmp_path, cancelled=token).code == 130
    assert load(path / "suite.json") == original

    def fail(*args):
        raise RuntimeError("build error")

    monkeypatch.setattr(jobs, "prepare_stack", fail)
    assert run_profile(request, output=tmp_path).code == 1
    assert load(path / "suite.json") == original
    assert len(list((path / "reruns").glob("*/suite.json"))) == 2


def test_cancel_queued_model_and_keep_old_result(suite, tmp_path):
    path, _ = suite
    before = load(path / "suite.json")["models"]
    token = Cancellation()
    token.cancel("tiny_mlp")
    updates = []
    result = run_profile(
        SuiteRerun(path.name, ("tiny_mlp", "tiny_cnn")),
        output=tmp_path,
        cancelled=token,
        on_progress=updates.append,
    )
    after = load(path / "suite.json")
    assert result.code == 1 and after["status"] == "mismatch"
    assert updates[-1].rerun_status == "failed" and updates[-1].status == "mismatch"
    assert after["models"]["tiny_mlp"] == before["tiny_mlp"]
    assert after["models"]["tiny_cnn"]["status"] == "passed"
    batch = load(updates[0].rerun_path / "suite.json")
    assert batch["models"]["tiny_mlp"]["status"] == "cancelled"


def test_changed_source_does_not_invalidate_other_attempts(suite, tmp_path, monkeypatch):
    path, _ = suite
    original = load(path / "models/tiny_mlp/manifest.json")
    source = jobs.inspect_sources
    commits = iter(["first", "second"])
    monkeypatch.setattr(
        jobs,
        "inspect_sources",
        lambda *a, **kw: ({"workbench": {"commit": next(commits), "dirty": False}}, {}),
    )
    request = SuiteRerun(path.name, ("tiny_cnn",))
    assert run_profile(request, output=tmp_path).code == 1
    state = load(path / "suite.json")
    assert state["source_changed"]
    run = resolve_run(tmp_path, state["models"]["tiny_cnn"]["run_id"])
    assert load(run / "manifest.json")["source_changed"]
    assert load(path / "models/tiny_mlp/manifest.json") == original
    monkeypatch.setattr(jobs, "inspect_sources", source)
    assert run_profile(request, output=tmp_path).code == 0
    assert not load(path / "suite.json")["source_changed"]


def test_validate_before_writing(suite, tmp_path):
    path, _ = suite
    args = ["suite", "--output", str(tmp_path), "--rerun", path.name]
    assert main(args) == 1
    assert main([*args, "--models", "tiny_mlp", "--seed", "42"]) == 1
    assert main([*args, "--models", "tiny_mlp", "--retry", path.name]) == 1
    for models in ((), ("alexnet",), ("tiny_cnn", "tiny_cnn")):
        with pytest.raises(ValueError, match="distinct models"):
            run_profile(SuiteRerun(path.name, models), output=tmp_path)
    for name in ("..", str(path), "../suites/" + path.name, "unknown"):
        with pytest.raises(ValueError, match="run store"):
            run_profile(SuiteRerun(name, ("tiny_cnn",)), output=tmp_path)
    request = SuiteRerun(path.name, ("tiny_cnn",))
    with suite_lock(path), pytest.raises(ValueError, match="Another operation"):
        run_profile(request, output=tmp_path)
    save(path / "suite.json", {**load(path / "suite.json"), "status": "running"})
    with pytest.raises(ValueError, match="active suite"):
        run_profile(request, output=tmp_path)
    assert not (path / "reruns").exists()
