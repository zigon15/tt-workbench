"""Compiler settings, variant selection and per-run diagnostics."""

import json
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from profiler.api import catalog, resolve_job
from profiler.cli import main, parser, request_from_args
from profiler.optimizations import MAXIMUM_PERFORMANCE, compiler_options, worker_environment
from profiler.report import compiler_artifacts
from profiler.sweeps import stock_reference
from tt_explorer.profiling.dialog import ProfileDialog
from tt_trace.artifacts import WORKSPACE, save


def request(*flags):
    config = WORKSPACE / "benchmarks/presets/resnet18-inference.json"
    args = parser().parse_args(["suite", "--config", str(config), *flags])
    return request_from_args(args)


def test_native_and_extended_controls(tmp_path):
    maximum = resolve_job(request("--maximum-performance")).profiles[0].optimizations
    assert maximum == MAXIMUM_PERFORMANCE
    fx, pjrt = compiler_options(maximum)
    assert all(fx.values())
    assert pjrt["enable_create_d2m_subgraphs"] == "true"
    assert pjrt["experimental_enable_fusing_conv2d_with_multiply_pattern"] == "true"
    assert (
        resolve_job(request("--maximum-performance", "--no-d2m-fusion"))
        .profiles[0]
        .optimizations["d2m_fusion"]
        is False
    )
    extra = [
        "--optimizer-decision-trace",
        "--compiler-perf-metrics",
        "--eltwise-activation-fusion",
        "--row-major-layouts",
        "--l1-usage-percent",
        "85",
        "--max-legal-layouts",
        "128",
        "--conv-tuning",
        "full-inner",
    ]
    with pytest.raises(ValueError, match="compiler-controls"):
        resolve_job(request(*extra))
    with pytest.raises(ValueError, match="level 1"):
        resolve_job(request("--optimization-level", "0", "--d2m-fusion"))
    profiles = resolve_job(request(*extra, "--patch", "compiler-controls")).profiles
    for profile in profiles:
        root = tmp_path / profile.key
        assert resolve_job(
            {
                "version": 1,
                "profiles": [profile.preset()],
                "performance_patches": ["compiler-controls"],
            }
        ).profiles == (profile,)
        _, pjrt = compiler_options(profile.optimizations, root)
        assert pjrt["enable_eltwise_activation_fusion"] == "true"
        assert pjrt["enable_row_major_layouts"] == "true"
        assert pjrt["optimizer_decision_trace"] == "true"
        assert pjrt["optimizer_max_legal_layouts"] == "128"
        assert pjrt["optimizer_l1_usage_percent"] == "85"
        assert "TT_WORKBENCH_CONV_TUNING" not in pjrt
        estimates = Path(pjrt["ttnn_perf_metrics_output_file"])
        assert estimates == root / "reports/compiler/estimates.json"
        trace = estimates.parent / "decisions/0/main_decision_trace.json"
        trace.parent.mkdir(parents=True)
        save(trace, {})
        save(estimates.with_name("estimates_0.json"), {})
        assert compiler_artifacts(root / "reports", profile.optimizations) == {
            "compiler_perf_metrics": ["compiler/estimates_0.json"],
            "optimizer_decision_trace": ["compiler/decisions/0/main_decision_trace.json"],
        }


def test_preset_editor(tmp_path):
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    editor = ProfileDialog(None, catalog(), tmp_path, request())
    editor.maximum_performance.click()
    assert all(
        p.optimizations == MAXIMUM_PERFORMANCE for p in resolve_job(editor.validated()).profiles
    )
    for mode, extra, count in [("stock", [], 12), ("tuning", ["--patch", "compiler-controls"], 30)]:
        data = request("--compiler-sweep", mode, *extra)
        job = resolve_job(data)
        assert len(job.profiles) == count
        editor.populate(data)
        assert resolve_job(editor.validated()).profiles == job.profiles
    modes = ["--compiler-sweep", "precision", "--compiler-sweep", "executor"]
    full = request(*modes)
    assert full["workers"] == 6
    assert len(full["profiles"]) == 3 * (3 + 2)
    assert all(row["noc"] for row in full["profiles"])
    assert request(*modes, "--workers", "1")["workers"] == 1
    editor.populate(full)
    assert editor.picker.workers.currentData() == 6
    assert resolve_job(editor.validated()).profiles == resolve_job(full).profiles
    editor.close()
    app.processEvents()


@pytest.mark.parametrize("mode", ["stock", "baseline"])
def test_best_stock_filters_ineligible_results(tmp_path, capsys, mode):
    data = request("--compiler-sweep", mode)
    folder = tmp_path / "suites/test"
    folder.mkdir(parents=True)
    state = {"status": "mismatch", "models": {}, "provenance": {"build_id": "same"}}
    resolved = resolve_job(data).profiles
    save(folder / "configuration.json", {**data, "profiles": [p.preset() for p in resolved]})
    for p in resolved:
        directory = folder / "models" / p.key
        directory.mkdir(parents=True)
        label = p.variant.rsplit("--", 1)[-1]
        span = {"control": 100, "native": 80, "maximum": 50, "d2m": 40}.get(label, 120)
        state["models"][p.key] = {
            "status": "passed" if label in ("control", "native", "maximum", "d2m") else "failed"
        }
        save(
            directory / "manifest.json",
            {
                "status": "completed",
                "numeric_pass": True,
                "backend": p.backend,
                "fixture_sha256": str(p.size),
                "model_sha256": "model",
                "device_timing": True,
                "measured_steps": p.steps,
                "precision": p.precision,
                "backward": p.backward,
                "tolerances": p.tolerances,
                "optimizations": p.optimizations,
                "provenance": {"build_id": "same"},
                "source_changed": label == "maximum",
                "fallbacks": ["aten.foo"] if label == "d2m" else [],
                "benchmark": {
                    "summary": {
                        "step": {
                            "span_cycles": {"median": span, "covered": p.steps, "steps": p.steps}
                        }
                    }
                },
            },
        )
    save(folder / "suite.json", state)
    assert main(["best", "test", "--output", str(tmp_path)]) == 0
    reference = resolve_job(json.loads(capsys.readouterr().out))
    assert reference.suite["workers"] == 1
    winners = reference.profiles
    assert [p.variant for p in winners] == ["infer-32", "infer-64", "infer-224"]
    assert all(
        p.optimizations["conv_multiply_fusion"] and not p.optimizations["d2m_fusion"]
        for p in winners
    )
    for name in ("control", "native"):
        state["models"]["resnet18--infer-32--" + name]["status"] = "mismatch"
    save(folder / "suite.json", state)
    with pytest.raises(ValueError, match="No passing"):
        stock_reference(folder)


def test_phase4_profiles_and_routing(tmp_path):
    stock = resolve_job(request("--compiler-sweep", "baseline"))
    assert len(stock.profiles) == 24
    assert all(
        not p.optimizations["d2m_fusion"] and p.optimizations["math_fidelity"] == "hifi4"
        for p in stock.profiles
    )
    assert {p.optimizations["optimization_level"] for p in stock.profiles} == {1, 2}
    with pytest.raises(ValueError, match="no-patches"):
        resolve_job(request("--compiler-sweep", "baseline", "--patch", "compiler-controls"))
    with pytest.raises(ValueError, match="before"):
        resolve_job(request("--patch", "phase4-controls", "--patch", "compiler-controls"))
    with pytest.raises(ValueError, match="phase4-controls"):
        resolve_job(request("--conv-block-height", "32"))
    flags = ["--patch", "compiler-controls", "--patch", "phase4-controls"]
    for mode in ("convolution", "combined", "precision", "input", "executor"):
        data = request("--compiler-sweep", mode, *flags)
        profiles = resolve_job(data).profiles
        assert len({p.key for p in profiles}) == len(profiles)
        assert all(p.tolerances == stock.profiles[0].tolerances for p in profiles)
    profile = resolve_job(
        request(
            *flags,
            "--conv-full-inner",
            "--conv-tuning",
            "both-buffers",
            "--no-conv-halo-reallocation",
            "--conv-block-height",
            "32",
            "--optimizer-beam",
            "16",
            "--conv-shards",
            "auto-grid",
        )
    ).profiles[0]
    env = worker_environment(profile.optimizations)
    assert env["TT_WORKBENCH_FULL_INNER"] == "true"
    assert env["TT_WORKBENCH_REALLOCATE_HALO"] == "false"
    assert env["TT_WORKBENCH_BEAM"] == "16"
    assert env["TT_WORKBENCH_BLOCK_HEIGHT"] == "32"
    assert env["TT_WORKBENCH_CONV_TUNING"] == "both-buffers"
    assert env["TT_WORKBENCH_SHARD_POLICY"] == "auto-grid"
    assert all(v is None for v in worker_environment({}).values())
    assert not set(env).intersection(compiler_options(profile.optimizations)[1])


def test_packed_input_keeps_logical_image(tmp_path):
    import torch

    from profiler.worker import image_input

    x = torch.randn(1, 3, 8, 8).bfloat16()
    (tmp_path / "traces").mkdir()
    forward, packed = image_input(lambda t: t, x, tmp_path)
    assert packed.shape == (1, 8, 8, 3) and packed.is_contiguous()
    assert torch.equal(forward(packed), x)
    assert json.loads((tmp_path / "traces/input_packing.json").read_text())["host_ns"] >= 0
    assert compiler_options({"nhwc_input": True}) == ({}, {})
    with pytest.raises(ValueError, match="image inference"):
        resolve_job(request("--nhwc-input", "--backward", "native"))
