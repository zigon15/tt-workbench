import pytest

from profiler.api import Cancellation, ProfileRequest, resolve_job, run_profile
from profiler.cli import parser, request_from_args
from profiler.events import Progress
from tt_trace.artifacts import load, saved_profile, step_counts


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
    assert resolve_job(meta) == resolve_job(request)
