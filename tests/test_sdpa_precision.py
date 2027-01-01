"""Precision is part of both the fused SDPA program and workload identity."""

import json

import pytest

from profiler import api, campaign, patches
from profiler.cli import parser, request_from_args
from profiler.optimizations import compiler_options, worker_environment
from profiler.provenance import digest
from tt_trace.artifacts import WORKSPACE, save
from tt_trace.benchmarks import compare_metric
from tt_trace.effectiveness import evidence, sdpa_issue
from tt_trace.ranking import capture_meta, failures, workload

SETS = [
    "compiler-controls",
    "matmul-activation",
    "attention-permute",
]
BASE = {"math_fidelity": "hifi4", "fp32_acc": True}


def event(i, fidelity, fp32, operation="SDPAOperation"):
    return {
        "id": i,
        "step": i,
        "phase": "forward",
        "operation": operation,
        "attributes": {"compute_kernel_config": f"ComputeKernelConfig(fp32_dest_acc_en={fp32})"},
        "kernel_info": {"compute_kernels": [{"math_fidelity": fidelity}]},
    }


@pytest.mark.parametrize("mode", [None, "hifi2-bf16", "hifi4-bf16"])
def test_sdpa_dispatch(tmp_path, mode):
    opts = {**BASE, **({"sdpa_precision": mode} if mode else {})}
    meta = {"optimizations": opts, "warmup": 1}
    events = [
        event(0, "LoFi", 0),
        event(1, "HiFi4", 1, "MatmulDeviceOperation"),
        event(2, "HiFi2" if mode == "hifi2-bf16" else "HiFi4", int(not mode)),
    ]
    settings = evidence(tmp_path, meta, events, [])["settings"]
    by_key = {s["setting"]: s for s in settings}
    for key in ("math_fidelity", "fp32_acc"):
        assert by_key[key]["event_ids"] == [1]
        assert by_key["sdpa_" + key]["event_ids"] == [2]
        assert by_key["sdpa_" + key]["status"] == "applied"
    assert not sdpa_issue({**meta, "effective_settings": settings})
    assert worker_environment(opts)["TT_WORKBENCH_SDPA_PRECISION"] == mode
    assert compiler_options(opts) == compiler_options(BASE)
    assert workload(meta).get("sdpa_precision") == mode
    if mode:
        assert (
            "sdpa_precision"
            in compare_metric({"optimizations": BASE}, meta, "step", "span_cycles", 5)["warnings"]
        )
    filtered = evidence(tmp_path, meta, events, [], [1])["settings"]
    assert all(s["status"] == "inapplicable" for s in filtered if s["setting"].startswith("sdpa_"))


def test_recheck_old_fusion_without_mutating_capture(tmp_path):
    meta = {
        "optimizations": BASE,
        "provenance": {"performance_patches": {"sets": ["attention-permute"]}},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(meta))
    assert "missing SDPA precision evidence" in failures(capture_meta(tmp_path))
    report = tmp_path / "reports"
    report.mkdir()
    for bad in [event(2, "HiFi2", 0), event(2, "HiFi4", None), event(2, "HiFi2", 1)]:
        (report / "events.json").write_text(json.dumps([event(1, "HiFi4", 1), bad]))
        checked = capture_meta(tmp_path)
        assert "SDPA precision mismatch or incomplete evidence" in failures(checked)
        assert (
            "unverified SDPA precision"
            in compare_metric(checked, checked, "step", "span_cycles", 5)["warnings"]
        )
    assert json.loads(manifest.read_text()) == meta


def test_sdpa_campaigns(tmp_path):
    _, suites = campaign.validate(WORKSPACE / "benchmarks/campaigns/focus-xla-sdpa.json", tmp_path)
    _, regression = campaign.validate(
        WORKSPACE / "benchmarks/campaigns/resnet18-sdpa.json", tmp_path
    )
    assert regression["sdpa"]["profiles"] == regression["standard"]["profiles"]
    assert regression["sdpa"]["performance_patches"] == SETS
    assert set(suites) == {"infer-standard", "infer-fp32", "train-standard", "train-fp32"}
    for prefix in ("train", "infer"):
        base = suites[prefix + "-standard"]
        candidate = suites[prefix + "-fp32"]
        assert not base["performance_patches"]
        assert candidate["performance_patches"] == SETS
        assert base["profiles"] == candidate["profiles"]
        assert len(base["profiles"]) == 3
        for profile in candidate["profiles"]:
            assert "sdpa_precision" not in profile
            assert profile["math_fidelity"] == "hifi4" and profile["fp32_acc"]


def test_retired_options_require_saved_snapshot(tmp_path):
    catalog = api.catalog()
    assert "sdpa_precision" not in catalog["optimizations"]
    assert "sdpa_precision" not in catalog["choices"]
    assert "sdpa-precision" not in catalog["precision_patches"]
    assert "p5-compact-gradients" not in catalog["performance_patches"]
    assert "attention-permute" in catalog["performance_patches"]
    assert "tt-mlir/04-sdpa-config.patch" in catalog["standard_fixes"]
    assert "sdpa-config" not in catalog["candidate_patches"]
    with pytest.raises(ValueError, match="standard fix"):
        patches.local_set("sdpa-config")
    with pytest.raises(ValueError, match="standard fix"):
        patches.import_patch("sdpa-config", "tt-mlir", WORKSPACE / "README.md")
    for name in ("sdpa-precision", "p5-compact-gradients"):
        with pytest.raises(ValueError, match="Retired patch set"):
            patches.local_set(name)
    with pytest.raises(SystemExit):
        parser().parse_args(["suite", "--models", "tiny_mlp", "--sdpa-precision", "hifi2-bf16"])
    profile = {
        "version": 1,
        "experiment": "tiny_mlp",
        "backend": "ttsim",
        **BASE,
        "sdpa_precision": "hifi2-bf16",
    }
    trial = {"version": 1, "profiles": [profile], "performance_patches": SETS}
    with pytest.raises(ValueError, match="saved patch snapshot"):
        api.resolve_job(trial, tmp_path)

    def pinned_series(names):
        folder = tmp_path / "suites" / names[-1]
        manifest = []
        for name in names:
            relative = f"{name}/tt-mlir/01-saved.patch"
            file = folder / "patches/performance" / relative
            file.parent.mkdir(parents=True)
            file.write_text("--- a/a\n+++ b/a\n@@ -1 +1 @@\n-old\n+new\n")
            manifest.append({"path": relative, "sha256": digest(file)})
        info = {"sets": names, "files": manifest, "sha256": patches.fingerprint(manifest)}
        save(
            folder / "suite.json",
            {"suite_id": folder.name, "provenance": {"performance_patches": info}},
        )
        return {
            **trial,
            "performance_patches": names,
            "patch_snapshot": {"suite": folder.name, "sha256": info["sha256"]},
        }

    saved = pinned_series(SETS)
    original = [*SETS, "sdpa-config", "sdpa-precision"]
    with pytest.raises(ValueError, match="before"):
        api.resolve_job({**saved, "performance_patches": original[::-1]}, tmp_path)
    with pytest.raises(ValueError, match="requires"):
        api.resolve_job(saved, tmp_path)
    config = tmp_path / "pinned.json"
    config.write_text(json.dumps(pinned_series(original)))
    args = ["suite", "--config", str(config)]
    pinned = request_from_args(parser().parse_args(args))
    assert api.resolve_job(pinned, tmp_path).profiles[0].optimizations == {
        **BASE,
        "sdpa_precision": "hifi2-bf16",
    }
    standard = request_from_args(parser().parse_args([*args, "--no-patches"]))
    assert api.resolve_job(standard, tmp_path).profiles[0].optimizations == BASE


def test_sdpa_patch_series():
    source = patches.UPSTREAM / "tt-mlir"
    if not (source / ".git").is_dir():
        pytest.skip("requires reference TT sources")
    files = [
        patch
        for name in SETS
        for patch in sorted((patches.local_set(name)[1] / "tt-mlir").glob("*.patch"))
    ]
    assert patches.check_series(source, patches.git(source, "rev-parse", "HEAD"), files)
