"""Check standard CNN fixes, historical identities and the remaining candidates."""

import subprocess

import pytest

from profiler import patches
from profiler.api import resolve_job
from profiler.campaign import validate
from profiler.config import TOLERANCES
from profiler.patches import read_series
from profiler.scheduler import serial_training, worker_count
from tt_trace.artifacts import WORKSPACE, save


def standard_suite(tmp_path, name):
    _, stages = validate(WORKSPACE / f"benchmarks/campaigns/residual-guard-{name}.json", tmp_path)
    assert list(stages) == ["standard"]
    suite = stages["standard"]
    assert not suite.get("performance_patches")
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
    return suite


def test_native_guard_matrix(tmp_path):
    rows = standard_suite(tmp_path, "validation")["profiles"]
    assert len(rows) == 9
    assert {(p["size"], p["optimization_level"], p["conv_multiply_fusion"]) for p in rows} == {
        (size, level, fold)
        for size in (32, 64, 224)
        for level, fold in ((1, True), (2, True), (2, False))
    }
    assert all(p["backward"] == "none" for p in rows)


@pytest.mark.parametrize("name", ["residual-guard", "p2-residual-guard", "bf16-roundtrip"])
def test_promoted_names_require_original_snapshot(name, tmp_path):
    catalog = patches.patch_catalog()
    assert name not in catalog["candidate_patches"]
    assert not (WORKSPACE / "patches/candidates" / name).exists()
    with pytest.raises(ValueError, match="standard reference fix"):
        patches.local_set(name)
    with pytest.raises(ValueError, match="standard reference fix"):
        patches.import_patch(name, "tt-mlir", WORKSPACE / "README.md")
    suite = standard_suite(tmp_path, "validation")
    with pytest.raises(ValueError, match="standard reference fix"):
        resolve_job({**suite, "performance_patches": [name]}, tmp_path)


def test_standard_guards_include_regressions(tmp_path):
    fixes = patches.patch_catalog()["standard_fixes"]
    for file, regression in (
        ("tt-mlir/05-residual-guard.patch", "dynamic_residual_bias.mlir"),
        ("tt-mlir/06-bf16-roundtrip.patch", "preserve_bf16_roundtrip.mlir"),
    ):
        assert file in fixes
        patch = WORKSPACE / "patches/fixes" / file
        assert regression in patch.read_text()
        subprocess.run(["git", "apply", "--numstat", patch], check=True, cwd=tmp_path)


def test_both_promoted_guards_round_trip_from_saved_snapshot(tmp_path, monkeypatch):
    folder = tmp_path / "suites/original"
    suite = {"patches": ["p2-residual-guard", "bf16-roundtrip"]}
    kinds = {}
    with monkeypatch.context() as old:
        old.setattr(patches, "PATCHES", tmp_path / "old/performance")
        old.setattr(patches, "PROMOTED", frozenset())
        for name in ("residual-guard", "bf16-roundtrip"):
            patch = tmp_path / f"{name}.patch"
            patch.write_text(f"saved {name}")
            patches.import_patch(name, "tt-mlir", patch, kind="candidate")
        info = patches.archive(suite, tmp_path, folder, kinds=kinds)
    save(
        folder / "suite.json",
        {
            "suite_id": folder.name,
            "provenance": {"performance_patches": info, "patch_categories": kinds},
        },
    )
    suite["patch_snapshot"] = {"suite": folder.name, "sha256": info["sha256"]}
    saved, files = read_series(suite, tmp_path)
    assert saved == info
    assert list(files.values()) == [b"saved residual-guard", b"saved bf16-roundtrip"]


def test_combined_coverage_reuses_exact_resnet_inference_pair(tmp_path):
    first = standard_suite(tmp_path, "validation")
    second = standard_suite(tmp_path, "coverage")
    workloads = {
        "resnet18": 64,
        "residual_cnn": 16,
        "tiny_cnn": 8,
        "encoder_decoder_cnn": 32,
        "alexnet": 224,
    }
    profiles = resolve_job(second, tmp_path).profiles
    inference = [p for p in profiles if p.backward == "none"]
    training = [p for p in profiles if p.backward == "native"]
    assert len(inference) == 4 and len(training) == 5
    assert {p.experiment: p.size for p in training} == workloads
    assert {p.experiment for p in profiles if serial_training(p)} == {"alexnet", "resnet18"}
    assert all(not p.optimizations["conv_multiply_fusion"] for p in training)
    original = resolve_job(first, tmp_path).profiles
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
        assert suite["performance_patches"] == ["layout-safety"]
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
        p for name in ("validation", "coverage") for p in standard_suite(tmp_path, name)["profiles"]
    ]
    assert [len(s["profiles"]) for s in stages.values()] == [2, 5]
    for key, suite in stages.items():
        assert suite["performance_patches"] == ["layout-safety"]
        for p in suite["profiles"]:
            assert (p["experiment"] == "resnet18") == (key == "resnet18")
            assert (p["warmup"], p["steps"]) == (0, 1)
            assert any(
                {**r, "variant": p["variant"], "warmup": 0, "steps": 1} == p for r in reference
            )
    _, files = read_series(stages["resnet18"], tmp_path)
    assert len(files) == 3
    for name, data in files.items():
        assert b"+++ b/test" in data
        subprocess.run(
            ["git", "apply", "--numstat", WORKSPACE / "patches/candidates" / name],
            check=True,
            cwd=tmp_path,
        )
