"""Validate the paired guard campaigns without building or starting TT-Sim."""

import subprocess
from pathlib import Path

from profiler.api import resolve_job
from profiler.campaign import validate
from profiler.config import TOLERANCES
from profiler.patches import read_series
from tt_trace.artifacts import WORKSPACE


def paired_stages(tmp_path, name):
    _, stages = validate(WORKSPACE / f"investigation/residual-guard-{name}.json", tmp_path)
    for key, base in stages.items():
        if not key.startswith("standard"):
            continue
        candidate = stages[key.replace("standard", "guard")]
        assert not base.get("performance_patches")
        assert candidate["performance_patches"] == ["p2-residual-guard"]
        assert candidate["profiles"] == base["profiles"]
        assert candidate["workers"] == base["workers"]
        for p in resolve_job(candidate, tmp_path).profiles:
            assert p.backend == "ttsim" and p.precision == "bfloat16" and p.seed == 7
            assert p.tolerances == TOLERANCES["bfloat16"]
            assert p.optimizations["math_fidelity"] == "hifi4"
            assert p.optimizations["fp32_acc"] and not p.optimizations["d2m_fusion"]
            assert p.optimizations["const_eval"] and p.optimizations["const_eval_cpu"]
            assert p.device_timing
            if key == "standard":
                assert base["workers"] == 6 and (p.noc, p.warmup, p.steps) == (False, 1, 1)
            else:
                assert base["workers"] == (1 if key == "standard-training" else 6)
                assert (p.noc, p.warmup, p.steps) == (True, 1, 3)
    return stages


def test_native_guard_matrix(tmp_path):
    stages = paired_stages(tmp_path, "validation")
    assert list(stages) == ["standard", "guard", "standard-full", "guard-full"]
    rows = stages["standard"]["profiles"]
    assert len(rows) == 9
    assert {(p["size"], p["optimization_level"], p["conv_multiply_fusion"]) for p in rows} == {
        (size, level, fold)
        for size in (32, 64, 224)
        for level, fold in ((1, True), (2, True), (2, False))
    }
    assert all(p["backward"] == "none" for p in rows)
    _, files = read_series(stages["guard"], tmp_path)
    assert {Path(f).parts[1] for f in files} == {"tt-mlir"}
    for relative, data in files.items():
        assert data
        patch = WORKSPACE / "patches/performance" / relative
        subprocess.run(["git", "apply", "--numstat", patch], check=True, cwd=tmp_path)


def test_affected_workloads_remain_separate(tmp_path):
    stages = paired_stages(tmp_path, "coverage")
    assert {p["experiment"] for p in stages["guard"]["profiles"]} == {
        "resnet18",
        "residual_cnn",
        "tiny_cnn",
        "encoder_decoder_cnn",
        "alexnet",
    }
    assert all(p["backward"] == "native" for p in stages["guard-training"]["profiles"])
