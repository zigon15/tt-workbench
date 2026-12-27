"""Validate the paired guard campaigns without building or starting TT-Sim."""

import subprocess
from pathlib import Path

from profiler.api import resolve_job
from profiler.campaign import validate
from profiler.config import TOLERANCES
from profiler.patches import local_set, read_series
from profiler.scheduler import serial_training, worker_count
from tt_trace.artifacts import WORKSPACE


def paired_stages(tmp_path, name):
    _, stages = validate(WORKSPACE / f"benchmarks/campaigns/residual-guard-{name}.json", tmp_path)
    assert list(stages) == ["standard", "guard"]
    assert not stages["standard"].get("performance_patches")
    assert stages["guard"]["performance_patches"] == ["p2-residual-guard"]
    assert stages["standard"]["profiles"] == stages["guard"]["profiles"]
    for suite in stages.values():
        profiles = resolve_job(suite, tmp_path).profiles
        assert len(profiles) == 9 and not suite.get("fail_fast")
        assert worker_count(profiles, suite["workers"]) == 6
        for p in profiles:
            assert p.backend == "ttsim" and p.precision == "bfloat16" and p.seed == 7
            assert p.tolerances == TOLERANCES["bfloat16"]
            assert p.optimizations["math_fidelity"] == "hifi4"
            assert p.optimizations["fp32_acc"] and not p.optimizations["d2m_fusion"]
            assert p.optimizations["const_eval"] and p.optimizations["const_eval_cpu"]
            assert p.device_timing and p.noc and (p.warmup, p.steps) == (1, 3)
    return stages


def test_native_guard_matrix(tmp_path):
    stages = paired_stages(tmp_path, "validation")
    rows = stages["standard"]["profiles"]
    assert len(rows) == 9
    assert {(p["size"], p["optimization_level"], p["conv_multiply_fusion"]) for p in rows} == {
        (size, level, fold)
        for size in (32, 64, 224)
        for level, fold in ((1, True), (2, True), (2, False))
    }
    assert all(p["backward"] == "none" for p in rows)
    info, files = read_series(stages["guard"], tmp_path)
    # Existing cached builds use these exact patch hashes.
    assert info["sha256"] == "ceb6b5df8df2f2b6e15aaacac877147d8a2b153cee84ccc93d7d65c87cf20b8c"
    assert {Path(f).parts[1] for f in files} == {"tt-mlir"}
    for relative, data in files.items():
        assert data
        name, file = relative.split("/", 1)
        kind, folder = local_set(name)
        assert kind == "candidate" and folder.name == "residual-guard"
        patch = folder / file
        subprocess.run(["git", "apply", "--numstat", patch], check=True, cwd=tmp_path)


def test_combined_coverage_reuses_exact_resnet_inference_pair(tmp_path):
    first = paired_stages(tmp_path, "validation")
    second = paired_stages(tmp_path, "coverage")
    workloads = {
        "resnet18": 64,
        "residual_cnn": 16,
        "tiny_cnn": 8,
        "encoder_decoder_cnn": 32,
        "alexnet": 224,
    }
    for build in first:
        profiles = resolve_job(second[build], tmp_path).profiles
        inference = [p for p in profiles if p.backward == "none"]
        training = [p for p in profiles if p.backward == "native"]
        assert len(inference) == 4 and len(training) == 5
        assert {p.experiment: p.size for p in training} == workloads
        assert {p.experiment for p in profiles if serial_training(p)} == {"alexnet", "resnet18"}
        assert all(not p.optimizations["conv_multiply_fusion"] for p in training)
        original = resolve_job(first[build], tmp_path).profiles
        (shared,) = (p for p in original if p.variant == "infer-64--native")
        assert shared.profiler_program_support_count == 8000
        assert {p.experiment: p.size for p in [shared, *inference]} == workloads
        assert all(p.optimizations == shared.optimizations for p in inference)
        assert all(p.tt_mode == shared.tt_mode for p in inference)


def test_relu_diagnostics_preserve_native_training(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/relu-diagnostics.json", tmp_path)
    assert list(stages) == ["resnet18", "affected"]
    probes = []
    for suite in stages.values():
        assert suite["performance_patches"] == ["p2-residual-guard", "layout-safety"]
        for profile in resolve_job(suite, tmp_path).profiles:
            if profile.probe_relu:
                assert profile.backward == "native" and profile.probe_relu == "*"
                assert profile.tolerances == TOLERANCES["bfloat16"]
                assert not profile.noc and not profile.device_timing
                probes.append(profile.experiment)
    assert probes == ["resnet18", "tiny_cnn", "encoder_decoder_cnn", "residual_cnn"]


def test_layout_safety_reproducers_match_affected_cases(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/layout-safety-validation.json", tmp_path)
    assert list(stages) == ["resnet18", "affected"]
    reference = [
        p
        for name in ("validation", "coverage")
        for p in paired_stages(tmp_path, name)["guard"]["profiles"]
    ]
    assert [len(s["profiles"]) for s in stages.values()] == [2, 5]
    for key, suite in stages.items():
        assert suite["performance_patches"] == ["p2-residual-guard", "layout-safety"]
        for p in suite["profiles"]:
            assert (p["experiment"] == "resnet18") == (key == "resnet18")
            assert (p["warmup"], p["steps"]) == (0, 1)
            assert any(
                {**r, "variant": p["variant"], "warmup": 0, "steps": 1} == p for r in reference
            )
    info, files = read_series(stages["resnet18"], tmp_path)
    assert info["sha256"] == "838996c28ca8fcfed82db7aa06a2ad561e0eca53e319f8c5967b01fe2891da8f"
    candidates = {name: data for name, data in files.items() if name.startswith("layout-safety/")}
    assert len(candidates) == 3
    for name, data in candidates.items():
        assert b"+++ b/test" in data
        subprocess.run(
            ["git", "apply", "--numstat", WORKSPACE / "patches/candidates" / name],
            check=True,
            cwd=tmp_path,
        )
