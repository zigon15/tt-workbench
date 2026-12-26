import json

from tt_trace import benchmarks
from tt_trace.cycles import KernelSpan


def test_measurement_scope_and_missing_data(tmp_path, monkeypatch):
    (tmp_path / "traces").mkdir()
    events = []
    phases = []
    noc = []
    timings = {}
    for step in range(3):
        for i, phase in enumerate(("forward", "backward")):
            dispatch = 2 * step + i
            events.append(
                {"id": dispatch, "step": step, "phase": phase, "device": 0, "dispatch_id": dispatch}
            )
            phases.append(
                json.dumps({"step": step, "phase": phase, "synchronised_host_ns": 100 + step})
            )
            timings[0, dispatch] = KernelSpan(i * 50, i * 50 + 20 + step)
            noc.append(
                {
                    "event_id": dispatch,
                    "networks": [{"bytes": 10}, {"bytes": 2}],
                    "active_cores": 1,
                    "total_cores": 4,
                }
            )
    (tmp_path / "traces/phases.jsonl").write_text("\n".join(phases))
    monkeypatch.setattr(benchmarks, "read_kernel_cycles", lambda _: timings)

    def measure():
        return benchmarks.measurements(
            tmp_path, {"warmup": 1, "steps": 3}, events, noc, {}, lambda _: (8, 12)
        )

    result = measure()
    assert len(result["samples"]) == 6
    step = result["summary"]["step"]
    assert step["host_ns"]["median"] == 203
    assert step["cycles"]["median"] == 43
    assert step["span_cycles"]["median"] == 71.5
    assert step["payload_bytes"]["median"] == 24
    assert step["core_pct"]["median"] == 25
    assert step["padding_pct"]["median"] == 50
    assert step["peak_live_bytes"]["median"] is None
    timings[0, 5] = KernelSpan(50, None)
    noc.pop()
    summary = measure()["summary"]
    for key in ("cycles", "span_cycles", "payload_bytes"):
        assert summary["step"][key]["median"] is None
        assert summary["step"][key]["covered"] == 1
        assert summary["forward"][key]["covered"] == 2
