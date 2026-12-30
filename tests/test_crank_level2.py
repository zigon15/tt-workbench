"""Crank level 2 candidate selection and offline checks of real capture evidence."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from profiler import patches
from profiler.api import resolve_job
from profiler.provenance import CRANK_ROOT
from tt_trace.artifacts import WORKSPACE, load
from tt_trace.effectiveness import dispatch
from tt_trace.worker_log import read_worker_log

NAMES = ["crank-scatter-row", "crank-mock-mesh", "crank-transpose-compute"]
ROOT = WORKSPACE / "patches/candidates"
PRESET = WORKSPACE / "benchmarks/presets/crank-level2-regressions.json"


def test_combined_selection(tmp_path):
    preset = load(PRESET)
    job = resolve_job({**preset, "patches": NAMES}, tmp_path)
    assert job.profiles == resolve_job(preset, tmp_path).profiles
    assert job.suite["workers"] == 1 and not job.suite["fail_fast"]
    assert [(p.experiment, p.size) for p in job.profiles] == [
        ("decoder_upsample", 16),
        ("encoder_decoder_cnn", 32),
        ("tiny_mlp", 128),
    ]
    for p in job.profiles:
        assert (p.frontend, p.execution, p.precision) == ("crank", "compiled", "bfloat16")
        assert p.optimizations == {"optimization_level": 2}
        assert p.backward == "native" and p.steps == 1 and p.seed == 7
        assert not p.device_timing and not p.noc and not p.warmup
    info, files = patches.read_series(job.suite, tmp_path)
    assert info["sets"] == NAMES
    assert len(files) == len(NAMES)
    for name in NAMES:
        single = resolve_job({**preset, "patches": [name]}, tmp_path)
        _, individual = patches.read_series(single.suite, tmp_path)
        assert individual == {k: v for k, v in files.items() if k.startswith(name + "/")}
    for repo in ("tt-metal", "tt-mlir"):
        tree = CRANK_ROOT / "upstream" / repo
        if not (tree / ".git").is_dir():
            continue
        paths = [ROOT / key for key in files if key.split("/")[1] == repo]
        head = patches.git(tree, "rev-parse", "HEAD")
        for path in paths:
            patches.check_series(tree, head, [path])
        patches.check_series(tree, head, paths)


def test_candidate_regressions_are_not_build_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "patches/performance")
    patch = tmp_path / "test.patch"
    patch.write_text("test")
    patches.import_patch("crank-test", "tt-metal", patch, kind="candidate")
    request = {"patches": ["crank-test"]}
    before = patches.read_series(request, tmp_path)
    tests = patches.libraries()["candidate"] / "crank-test/tt-metal/tests"
    tests.mkdir()
    (tests / "test.py").write_text("test source")
    assert patches.read_series(request, tmp_path) == before
    tests.rename(tmp_path / "regressions")
    tests.symlink_to(tmp_path / "regressions")
    with pytest.raises(ValueError, match="regular .patch"):
        patches.read_series(request, tmp_path)


def test_profiled_simulator_log_filter(tmp_path):
    """Run the actual static initialiser with and without the logger fix."""
    src = CRANK_ROOT / "upstream/tt-mlir/tt-crank/src/common"
    if not src.is_dir() or not shutil.which("c++"):
        pytest.skip("requires TT-Crank sources and a host C++ compiler")
    target = tmp_path / "tt-crank/src/common"
    target.mkdir(parents=True)
    for file in ("preproc.hpp", "config.hpp", "config.cpp"):
        shutil.copyfile(src / file, target / file)
    main = tmp_path / "main.cpp"
    main.write_text(
        '#include <cstdlib>\n#include <cstdio>\nint main() { puts(getenv("TT_LOGGER_TYPES")); }\n'
    )
    exe = tmp_path / "logger"

    def compile_logger():
        subprocess.run(["c++", "-std=c++17", target / "config.cpp", main, "-o", exe], check=True)

    def logged(**env):
        return subprocess.check_output([exe], env=env, text=True).strip()

    settings = {"TT_CRANK_USE_SIMULATOR": "1", "TTNN_OP_PROFILER": "1"}
    compile_logger()
    assert logged(**settings) == "Always"
    subprocess.run(
        ["git", "apply", ROOT / "crank-mock-mesh/tt-mlir/01-mock-mesh.patch"],
        cwd=tmp_path,
        check=True,
    )
    compile_logger()
    assert logged(**settings) == "Always,Metal"
    assert logged(**settings, TT_LOGGER_TYPES="All") == "All"
    assert logged(TT_CRANK_USE_SIMULATOR="1", TTNN_OP_PROFILER="0") == "Always"
    assert logged(TTNN_OP_PROFILER="1") == logged(TT_CRANK_USE_SIMULATOR="1") == "Always"


@pytest.fixture(scope="module")
def capture():
    if not (folder := os.getenv("TT_CRANK_LEVEL2_SUITE")):
        pytest.skip("set TT_CRANK_LEVEL2_SUITE to the saved combined suite")
    root = Path(folder)
    suite = load(root / "suite.json")
    assert suite["source_changed"] is False
    provenance = suite["provenance"]
    info, _ = patches.read_series({"patches": NAMES}, root)
    assert provenance["performance_patches"] == info
    return root / "models"


def test_scatter_layout_and_native_gradient(capture):
    for model in ("decoder_upsample", "encoder_decoder_cnn"):
        run = capture / model
        events = load(run / "reports/events.json")
        scatters = [e for e in events if e["operation"] == "ScatterDeviceOperation"]
        assert len(scatters) == 1 and scatters[0]["phase"] == "backward"
        assert scatters[0]["attributes"]["opt_reduction"].endswith("::ADD")
        tensor = scatters[0]["output_tensors"][0]
        assert tensor["layout"] == "ROW_MAJOR"
        # A one-core block shard is legal. Check page width, not the layout name.
        layout = tensor["storage_type"]["memory_config"]["memory_layout"]
        if layout != "INTERLEAVED":
            config = scatters[0]["attributes"]["output_memory_config"]
            shape = re.search(r"shape=\[\d+,\s*(\d+)\]", config)
            assert shape and int(shape[1]) >= 256
        checks = load(run / "reports/comparison.json")
        if model == "decoder_upsample":
            assert checks["pass"] and all(t["max_abs"] == 0 for t in checks["tensors"])
            assert {r["tensor"] for r in checks["tensors"]} == {"y", "x.grad"}
        else:
            assert checks["training_quality"] == "pass"
            assert checks["gradient_steps"][0]["parameter_tensors"] == 6
            dx = next(t for t in checks["tensors"] if t["tensor"] == "x.grad")
            assert dx["cosine_similarity"] >= 0.99 and 0.95 <= dx["norm_ratio"] <= 1.05


def test_real_mock_mesh_separation(capture):
    for model in ("decoder_upsample", "encoder_decoder_cnn", "tiny_mlp"):
        run = capture / model
        meshes = read_worker_log(run).mock_meshes
        meta = load(run / "manifest.json")
        assert meshes == set(meta["mock_meshes"]) and meshes
        assert meta["fallbacks"] == []
        for mock, file in ((False, "events"), (True, "mock_dispatches")):
            events = load(run / f"reports/{file}.json")
            assert events
            assert len(events) == meta["mock_dispatches" if mock else "events"]
            for event in events:
                if event.get("cached_metadata"):
                    continue
                ids = {
                    t["storage_type"]["device_id"]
                    for key in ("input_tensors", "optional_input_tensors", "output_tensors")
                    for t in event.get(key) or []
                    if t and "device_id" in (t.get("storage_type") or {})
                }
                assert (bool(ids) and ids <= meshes) == mock


def test_transpose_query_matches_runtime(capture):
    run = capture / "encoder_decoder_cnn"
    ir = (run / "graphs/irs/graph_1_backward.ttnn.mlir").read_text()
    (transpose,) = [line for line in ir.splitlines() if '"ttnn.conv_transpose2d"' in line]
    assert "fp32_dest_acc_en = true" in transpose and "math_approx_mode = false" in transpose
    for file in ("events", "mock_dispatches"):
        events = load(run / f"reports/{file}.json")
        convs = [
            e
            for e in events
            if e["phase"] == "backward" and e["operation"] == "Conv2dDeviceOperation"
        ]
        assert len(convs) == 6
        for event in convs:
            assert dispatch(event)["fp32_acc"] is True
            assert dispatch(event)["math_fidelity"] == "hifi4"
            assert "math_approx_mode=0" in event["attributes"]["compute_kernel_config"]
