from copy import deepcopy

import pytest

from profiler.api import resolve_job
from profiler.capture import manifest
from tt_trace.artifacts import save
from tt_trace.ranking import candidates, exclusions, winners, workload


def timed_suite(tmp_path):
    folder = tmp_path / "suites" / "example"
    info = {"build_id": "stock", "suite_id": "example"}
    state = {"suite_id": "example", "status": "failed", "models": {}, "provenance": info}
    folder.mkdir(parents=True)
    save(folder / "suite.json", state)
    rows = []
    for label, span in [("control", 100), ("winner", 75), ("broken", 10)]:
        p = resolve_job(
            {
                "version": 1,
                "experiment": "resnet18",
                "backend": "ttsim",
                "backward": "none",
                "noc": True,
                "steps": 1,
                "variant": label,
            }
        ).profiles[0]
        path = folder / "models" / p.key
        path.mkdir(parents=True)
        m = manifest(path, p, info)
        m.update(
            status="completed",
            numeric_pass=True,
            model_sha256="model",
            fixture_sha256="fixture",
            fallbacks=["aten.add"] if label == "broken" else [],
            benchmark={
                "summary": {"step": {"span_cycles": {"steps": 1, "covered": 1, "median": span}}}
            },
        )
        save(path / "manifest.json", m)
        state["models"][p.key] = {"status": "passed"}
        rows.append(p.preset())
    save(folder / "suite.json", state)
    save(folder / "configuration.json", {"version": 1, "profiles": rows})
    return folder


def test_winners_and_exclusions(tmp_path):
    folder = timed_suite(tmp_path)
    preset, ids = winners(folder)
    assert ids == ["example:resnet18--winner"]
    assert resolve_job(preset).profiles[0].variant == "winner"
    assert winners(folder, variant="control")[1] == ["example:resnet18--control"]
    with pytest.raises(ValueError, match="eligible"):
        winners(folder, variant="broken")
    meta = next(candidates(folder))[1]
    for changes in (
        {"source_changed": True},
        {"numeric_pass": False},
        {"provenance": {}},
        {"backward": "native", "training_quality": "warning"},
        {"tolerances": {}},
        {"measured_steps": 2},
        {"optimizations": {"compiler_perf_metrics": True}},
    ):
        assert exclusions({**meta, **changes})
    other = deepcopy(meta)
    other["optimizations"]["math_fidelity"] = "lofi"
    assert workload(meta) != workload(other)
