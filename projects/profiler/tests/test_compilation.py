import json

from profiler.api import ProfileRequest, resolve_job
from profiler.cli import main
from tt_trace.artifacts import save
from tt_trace.compilation import collect, summary
from tt_trace.ranking import failures


def test_compilation_log_recovery(tmp_path, capsys):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "worker.log").write_text(
        "JIT cache stats: no build info recorded\n"
        "JIT cache stats: 0/1 hits (0.0%) [0 cached, 3 build-once dedup, ...]\n"
        "BuildKernels | Build state hash mismatch in directory\n"
        "BuildKernels | Need to JIT build because file a no longer exists.\n"
        "BuildKernels | JIT telemetry [JitBuildState::build]: count=10, total=811.235ms\n"
        "JIT cache stats: 3/4 hits (75.0%) [2 cached, 7188 build-once dedup, ...]\n"
    )
    (logs / "xla-metrics.txt").write_text(
        "Counter: CachedCompile\n  Value: 1\nCounter: UncachedCompile\n  Value: 2\n"
        "Metric: CompileTime\n  TotalSamples: 2\n  Accumulator: 01m36s815ms187.863us\n"
    )
    save(tmp_path / "manifest.json", {"run_id": tmp_path.name})
    assert main(["compilation", str(tmp_path), "--json"]) == 0
    (stats,) = json.loads(capsys.readouterr().out)
    assert stats["jit_hit_pct"] == 75 and stats["jit_misses"] == 1
    assert stats["jit_cached_objects"] == 2 and stats["jit_build_once_dedup"] == 7188
    assert stats["jit_build_accumulated_s"] == 811.235 / 1000
    assert stats["jit_diagnostics"] == {"recipe_changed": 1, "dependency_missing": 1}
    assert stats["xla_compile_s"] == 96.815187863
    assert stats["xla_cached"] == 1 and stats["xla_uncached"] == 2
    assert "3/4 hits" in summary(stats)
    save(logs / "compilation.json", {"xla_compile_s": 96.8149})
    assert collect(tmp_path, {})["xla_compile_s"] == 96.8149


def test_missing_and_partial_measurements(tmp_path):
    (tmp_path / "traces").mkdir()
    (tmp_path / "traces/phases.jsonl").write_text(
        '{"step":0,"phase":"forward","synchronised_host_ns":250000000}\n'
        '{"step":1,"phase":"forward","synchronised_host_ns":100000000}\n'
    )
    cfg = {"warmup_steps": 1, "total_steps": 3}
    assert collect(tmp_path, cfg) == {}
    assert collect(tmp_path, {**cfg, "backward": "none"}) == {"warmup_s": 0.25}
    (profile,) = resolve_job(ProfileRequest(backend="ttsim", jit_diagnostics=True)).profiles
    assert "compiler diagnostics" in failures(profile.preset())
