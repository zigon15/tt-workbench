import pytest

from profiler.api import Cancellation, ProfileRequest, resolve_job, run_profile
from profiler.cli import parser, request_from_args
from profiler.events import Progress
from tt_trace.artifacts import load, saved_profile, step_counts


def test_tt_api_freezes_source_before_running(tmp_path, monkeypatch):
    from profiler import interactive, workspace

    calls = []
    monkeypatch.setattr(workspace, "isolated_default", lambda: True)
    monkeypatch.setattr(interactive, "run_managed", lambda *args, **kw: calls.append((args, kw)))
    request = ProfileRequest(backend="ttsim", experiment="tiny_mlp")
    run_profile(request, output=tmp_path, allow_dirty=True, purpose="candidate")
    args, options = calls.pop()
    assert args[:2] == (request.preset(), tmp_path)
    assert options["dirty"] and options["purpose"] == "candidate"


def test_requests_and_legacy_rerun(tmp_path):
    request = ProfileRequest(experiment="tiny_mlp", seed=0, warmup=1, steps=2)
    args = parser().parse_args(["run", "tiny_mlp", "--seed", "0", "--warmup", "1", "--steps", "2"])
    job = resolve_job(request, tmp_path)
    assert resolve_job(request_from_args(args), tmp_path) == job
    legacy = {"format": 1, "run_id": "old", "steps": 3, "warmup": 1, "profile": request.preset()}
    assert step_counts(legacy) == (1, 2, 3)
    assert resolve_job(legacy, tmp_path) == job
    with pytest.raises(ValueError):
        resolve_job({**saved_profile(legacy), "allow_dirty": True})


def test_cancel_before_start(tmp_path):
    token = Cancellation()
    token.cancel()
    result = run_profile(ProfileRequest(), output=tmp_path, cancelled=token, allow_dirty=True)
    assert result.status == "cancelled"
    assert load(result.path / "manifest.json")["cancelled"]
    assert not (result.path / "inputs/fixture.pt").exists()


def test_api_roundtrip(tmp_path):
    updates = []
    request = ProfileRequest(experiment="tiny_mlp", steps=1, warmup=1, backward="none")
    result = run_profile(request, output=tmp_path, on_progress=updates.append, allow_dirty=True)
    assert result.status == "completed"
    assert any(isinstance(event, Progress) and event.completed == 2 for event in updates)
    meta = load(result.path / "manifest.json")
    assert step_counts(meta) == (1, 1, 2)
    assert set(meta["host_rss_by_stage"]) == {"fixtures", "worker", "report"}
    assert meta["peak_host_rss_bytes"] == max(meta["host_rss_by_stage"].values()) > 0
    assert "timeout" not in meta
    activity = [u for u in updates if u.event == "activity"]
    assert activity[-1].peak_host_rss_bytes == meta["peak_host_rss_bytes"]
    assert resolve_job(meta) == resolve_job(request)


def test_no_execution_records_fail_before_publication(tmp_path, monkeypatch):
    from profiler import capture
    from profiler.events import Failure

    def skip_worker(run, *_):
        assert load(run / "manifest.json")["status"] == "running"

    monkeypatch.setattr(capture, "execute", skip_worker)
    events = []
    result = run_profile(
        ProfileRequest(steps=1), output=tmp_path, on_progress=events.append, allow_dirty=True
    )
    meta = load(result.path / "manifest.json")
    assert result.status == meta["status"] == "failed"
    assert "No CPU operations" in meta["error"]
    assert meta["error"] in (result.path / "reports/summary.md").read_text()
    assert [event.message for event in events if isinstance(event, Failure)] == [meta["error"]]
