"""Keep report RAM reserved while sharing simulation slots."""

import threading

import pytest

from profiler import campaign_runner, capture, scheduler, tiers
from profiler.api import Cancellation
from profiler.config import resolve
from tt_trace.artifacts import load
from tt_trace.benchmarks import compare_metric
from tt_trace.ranking import workload


def test_async_report_plan_and_eta(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 100)
    with pytest.raises(ValueError, match="requires --overlap"):
        tiers.plan(tmp_path, "focus", mode="both", async_reports=True)
    spec, suites = tiers.plan(
        tmp_path, "focus", mode="both", overlap=True, async_reports=True, workers=2
    )
    history = {}
    for data in suites.values():
        for p in tiers.resolve_job(data, tmp_path).profiles:
            key = campaign_runner.estimate_key(
                {**vars(p), "warmup_steps": p.warmup, "measured_steps": p.steps}
            )
            history[key] = [(10, 100, 3)]
    result = tiers.preview(tmp_path, spec, suites, history=history)
    assert result["overlap"] == {"workers": 2, "async_reports": True}
    # Three waves of two 7s executions. Last pair reports one at a time.
    assert result["seconds"] == 27
    history[key] = [(10, 100)]
    assert tiers.preview(tmp_path, spec, suites, history=history)["seconds"] is None


def test_report_slot_reuse_preserves_budget_and_exclusivity(tmp_path, monkeypatch):
    output = tmp_path / "suites/one"
    output.mkdir(parents=True)
    profiles = [
        resolve(tmp_path, {"backend": "ttsim", "experiment": "tiny_mlp", "variant": str(i)})
        for i in range(4)
    ]
    profiles.append(
        resolve(tmp_path, {"backend": "ttsim", "experiment": "alexnet", "backward": "native"})
    )
    state = {
        "suite_id": output.name,
        "provenance": {
            "workers": 2,
            "shared_queue": True,
            "async_reports": True,
            "memory_budget_gib": 9,
            "campaign_id": "example",
        },
        "models": {p.key: {"status": "queued"} for p in profiles},
    }
    pending = set()
    slots = set()
    lock = threading.Lock()
    third = threading.Event()
    reporting = threading.Event()
    finished = []

    def simulation(p, notify, cancelled, *, run, provenance, tracy):
        with lock:
            if scheduler.serial_training(p):
                assert not pending and len(finished) == 4
            else:
                assert len(pending) < 3
            pending.add(p.key)
            slots.add(provenance["slot"])
            if len(pending) == 3:
                third.set()
        if third.is_set():
            assert reporting.wait(5)

        def report():
            reporting.set()
            assert third.wait(5), "a report still occupied a simulation slot"
            with lock:
                pending.remove(p.key)
                finished.append(p.key)
            return 2 if p == profiles[1] else 0

        return capture.PendingReport(report)

    monkeypatch.setattr(scheduler, "capture", simulation)
    scheduler.schedule_batches(
        tmp_path, [scheduler.Batch(output, profiles, lambda _: None, state, None)], Cancellation()
    )
    assert not pending and slots == {0, 1}
    assert len(finished) == len(profiles)
    assert state["scheduling"]["peak_reserved_gib"] == 9
    assert state["scheduling"]["report_overlap"]
    assert load(output / "suite.json")["models"][profiles[1].key]["status"] == "mismatch"


def test_queued_report_pauses_without_losing_checkpoint(tmp_path, monkeypatch):
    cfg = {"execution_sha256": "verified", "stage": "report", "status": "running"}
    monitor = capture.Monitor(tmp_path, lambda _: None, lambda: False)
    monkeypatch.setattr(capture, "publish_report", lambda *_: pytest.fail("started during pause"))
    assert capture.finish_report(tmp_path, cfg, monitor, lambda: True, queued=0) == 130
    saved = load(tmp_path / "manifest.json")
    assert saved["cancelled"] and saved["execution_sha256"] == "verified"


def test_async_comparisons_are_separate():
    meta = {
        "format": 2,
        "warmup_steps": 0,
        "measured_steps": 1,
        "provenance": {"shared_queue": True},
    }
    other = {**meta, "provenance": {**meta["provenance"], "async_reports": True}}
    assert workload(meta) != workload(other)
    result = compare_metric(meta, other, "step", "span_cycles", 1)
    assert "asynchronous reporting" in str(result)
