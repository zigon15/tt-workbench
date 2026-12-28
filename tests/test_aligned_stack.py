"""Isolation, provenance and matched Workbench campaigns for the compiler uplift."""

import hashlib
from pathlib import Path

import pytest

from profiler import build, crank_stack, firmware, op_model, patches
from profiler.api import ProfileRequest, resolve_job
from profiler.campaign import validate
from profiler.capture import manifest
from profiler.cli import parser, request_from_args
from profiler.provenance import ALIGNED_ROOT, CRANK_ROOT, digest
from tt_trace.artifacts import OUTPUT, WORKSPACE, load, save, saved_profile
from tt_trace.benchmarks import compare_metric
from tt_trace.patches import ALIGNED_CANDIDATES
from tt_trace.ranking import workload


def test_stack_selection_and_replay(tmp_path):
    ref = resolve_job(ProfileRequest(backend="ttsim")).profiles[0]
    args = parser().parse_args(["run", "--backend", "ttsim", "--stack", "aligned"])
    aligned = resolve_job(request_from_args(args)).profiles[0]
    crank = resolve_job(ProfileRequest(backend="ttsim", frontend="crank")).profiles[0]
    assert (ref.stack, aligned.stack, crank.stack) == ("reference", "aligned", "aligned")
    assert [p.source_stack for p in (ref, aligned, crank)] == ["reference", "aligned", "crank"]
    before, after = (manifest(tmp_path, p, {}) for p in (ref, aligned))
    legacy = {k: v for k, v in before.items() if k not in ("stack", "frontend", "execution")}
    assert resolve_job(saved_profile(legacy)).profiles == (ref,)
    assert resolve_job(saved_profile(after)).profiles == (aligned,)
    assert workload(legacy) == workload(before) != workload(after)
    assert "compiler stack" in compare_metric(legacy, after, "step", "span_cycles", 5)["warnings"]
    for invalid in (
        ProfileRequest(backend="cpu", stack="aligned"),
        ProfileRequest(backend="ttsim", frontend="crank", stack="reference"),
        {"version": 1, "profiles": [ref.preset(), {**aligned.preset(), "variant": "new"}]},
        {"version": 1, "profiles": [ref.preset()], "patches": ["aligned-conv-reader"]},
    ):
        with pytest.raises(ValueError, match="stack"):
            resolve_job(invalid)


def test_stack_roots_are_disjoint():
    assert build.stack_root({}) == OUTPUT
    assert build.stack_root({"runtime": "crank", "stack": "aligned"}) == CRANK_ROOT
    assert build.stack_root({"runtime": "source", "stack": "aligned"}) == ALIGNED_ROOT
    key = "a" * 64
    original = build.stack_root({"performance_stack": key})
    upgraded = build.stack_root({"performance_stack": key, "stack": "aligned"})
    assert original == patches.CACHE / key
    assert upgraded == ALIGNED_ROOT / "cache/performance" / key
    assert build.stack_command(ALIGNED_ROOT, "build")[2:] == ["--aligned", "build"]
    assert build.stack_command(upgraded, "worker")[2:] == [
        "--aligned",
        "--performance-stack",
        upgraded,
        "worker",
    ]
    assert "--aligned" not in build.stack_command(original, "worker")


def test_alignment_campaign_is_one_unpatched_diagnostic(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/alignment-xla.json", tmp_path)
    assert list(stages) == ["aligned"]
    job = resolve_job(stages["aligned"], tmp_path)
    assert job.suite["workers"] == 1 and not job.suite.get("performance_patches")
    (p,) = job.profiles
    assert (p.frontend, p.stack, p.experiment) == ("xla", "aligned", "batchnorm_check")
    assert (p.steps, p.warmup, p.noc, p.device_timing) == (1, 0, False, False)
    assert p.backward == "native" and p.precision == "bfloat16"
    assert p.optimizations == {
        "optimization_level": 0,
        "math_fidelity": "hifi4",
        "fp32_acc": True,
        "d2m_fusion": False,
    }


def test_batchnorm_candidate_requires_aligned_stack():
    profile = ProfileRequest(backend="ttsim", experiment="batchnorm_check").preset()
    suite = {"version": 1, "profiles": [profile], "patches": ["aligned-batchnorm"]}
    with pytest.raises(ValueError, match="requires --stack aligned"):
        resolve_job(suite)
    profile["stack"] = "aligned"
    assert resolve_job(suite).suite["performance_patches"] == ["aligned-batchnorm"]
    with pytest.raises(ValueError, match="both include"):
        resolve_job({**suite, "patches": ["aligned-batchnorm", "aligned-bn-buffers"]})
    for invalid in (
        ["aligned-conv-partials"],
        ["aligned-conv-partials", "aligned-conv-blocks"],
        ["aligned-batch-mean", "aligned-batchnorm"],
    ):
        with pytest.raises(ValueError, match="before"):
            resolve_job({**suite, "patches": invalid})


def test_aligned_layer_isolation(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/alignment-layers.json", tmp_path)
    standard = resolve_job(stages.pop("standard"), tmp_path)
    assert not standard.suite.get("performance_patches")
    assert len(standard.profiles) == len(stages) == 4
    for data, control, patch in zip(
        stages.values(),
        standard.profiles,
        ("aligned-batchnorm", "aligned-pool-ties", "aligned-scatter", "aligned-conv-reader"),
        strict=True,
    ):
        job = resolve_job(data, tmp_path)
        assert job.profiles == (control,) and job.suite["performance_patches"] == [patch]
        assert control.stack == "aligned" and control.backward == "native"
        assert control.steps == 1 and not control.warmup and not control.device_timing
        assert job.suite["workers"] == 1


def test_aligned_costs_match_passing_layers(tmp_path):
    root = WORKSPACE / "benchmarks/campaigns"
    _, cold = validate(root / "alignment-layers.json", tmp_path)
    _, timed = validate(root / "alignment-costs.json", tmp_path)
    assert set(timed) == {"bn-control", "batchnorm", "pool", "scatter", "reader-control", "reader"}
    for key, data in timed.items():
        (profile,) = data["profiles"]
        assert data["workers"] == 1
        if key.endswith("-control"):
            assert not data.get("performance_patches")
            paired = timed["batchnorm" if key == "bn-control" else "reader"]
            assert profile == paired["profiles"][0]
        else:
            assert data["performance_patches"] == cold[key]["performance_patches"]
            assert profile == dict(cold[key]["profiles"][0], warmup=1, steps=2, device_timing=True)


def test_combined_block_uses_one_copy_of_each_fix(tmp_path):
    preset = load(WORKSPACE / "benchmarks/presets/alignment-block.json")
    job = resolve_job(preset, tmp_path)
    assert job.profiles == resolve_job({**preset, "patches": []}, tmp_path).profiles
    (profile,) = job.profiles
    assert profile.stack == "aligned" and profile.experiment == "resnet18_block"
    assert profile.size == 8 and profile.backward == "native" and not profile.device_timing
    assert set(preset["patches"]) == ALIGNED_CANDIDATES - {"aligned-cnn", "aligned-bn-buffers"}
    _, files = patches.read_series(job.suite, tmp_path)
    assert sum(path.endswith("/03-batch-norm.patch") for path in files) == 1


def test_split_cnn_snapshot(tmp_path):
    name = "aligned-cnn"
    active = set(patches.available("candidate"))
    assert active.intersection(ALIGNED_CANDIDATES) == ALIGNED_CANDIDATES - {name}
    with pytest.raises(ValueError, match="split"):
        patches.read_series({"patches": [name]}, tmp_path)
    root = WORKSPACE / "patches/candidates"
    original = dict(patches.referenced_fixes(root / name / "fixes.json"))
    path = "tt-metal/03-conv-partials.patch"
    original[path] = (root / "aligned-conv-partials" / path).read_bytes()
    folder = tmp_path / "suites/original"
    files = []
    for path, data in sorted(original.items()):
        dest = folder / "patches/candidates" / name / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        files.append({"path": f"{name}/{path}", "sha256": hashlib.sha256(data).hexdigest()})
    sha = "1c85fc51ea64d1e52fed2265a0ef773c5d0952f18588c31087a7bf88076ca001"
    info = {"sets": [name], "files": files, "sha256": sha}
    provenance = {"performance_patches": info, "patch_categories": {name: "candidate"}}
    save(folder / "suite.json", {"suite_id": "original", "provenance": provenance})
    suite = {"patches": [name], "patch_snapshot": {"suite": "original", "sha256": sha}}
    assert patches.read_series(suite, tmp_path)[0] == info


@pytest.mark.parametrize(
    "name,count,expected_hash",
    [
        (
            "aligned-batchnorm",
            3,
            "d9ed2cf8b34e4edf6850033655cd3ab8131749d3ed44b0d415697e757bc5ab8d",
        ),
    ],
)
def test_candidate_snapshot_is_self_contained(tmp_path, monkeypatch, name, count, expected_hash):
    suite = {"patches": [name]}
    folder = tmp_path / "suites/original"
    folder.mkdir(parents=True)
    kinds = {}
    info = patches.archive(suite, tmp_path, folder, kinds=kinds)
    assert len(info["files"]) == count
    # Includes the original flat paths and application order.
    assert info["sha256"] == expected_hash
    assert kinds == {name: "candidate"}
    save(
        folder / "suite.json",
        {
            "suite_id": "original",
            "provenance": {"performance_patches": info, "patch_categories": kinds},
        },
    )
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "missing/performance")
    saved = {**suite, "patch_snapshot": {"suite": "original", "sha256": info["sha256"]}}
    assert patches.read_series(saved, tmp_path)[0] == info


def test_candidate_rejects_changed_or_escaping_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "performance")
    file = tmp_path / "fixes/tt-metal/01-example/01-example.patch"
    file.parent.mkdir(parents=True)
    file.write_text("original")
    path = tmp_path / "fixes.json"
    save(path, {"tt-metal/01-example.patch": digest(file)})
    file.write_text("edited")
    with pytest.raises(ValueError, match="changed"):
        list(patches.referenced_fixes(path))
    save(path, {"tt-metal/../01-example.patch": digest(file)})
    with pytest.raises(ValueError, match="Invalid"):
        list(patches.referenced_fixes(path))


def test_linked_fix_folder_cannot_enter_catalog_or_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "performance")
    repo = tmp_path / "fixes/tt-metal"
    repo.mkdir(parents=True)
    other = tmp_path / "other"
    other.mkdir()
    file = other / "01-guard.patch"
    file.write_text("guard")
    (other / "README.md").write_text("test guard")
    (repo / "01-guard").symlink_to(other)
    assert patches.patch_catalog()["standard_fixes"] == []
    path = tmp_path / "fixes.json"
    save(path, {"tt-metal/01-guard.patch": digest(file)})
    with pytest.raises(ValueError, match="linked reference fix"):
        list(patches.referenced_fixes(path))


@pytest.mark.skipif(
    not (ALIGNED_ROOT / "upstream/tt-metal/.git").exists(), reason="requires aligned bootstrap"
)
@pytest.mark.parametrize(
    "sets",
    [
        ("aligned-batchnorm",),
        tuple(load(WORKSPACE / "benchmarks/presets/alignment-block.json")["patches"]),
    ],
)
def test_port_against_actual_sources(tmp_path, sets):
    for repo in ("tt-metal", "tt-mlir"):
        root = ALIGNED_ROOT / "upstream" / repo
        sha = patches.git(root, "rev-parse", "HEAD")
        files = []
        for name in sets:
            _, series = patches.read_series({"patches": [name]}, tmp_path)
            for rel, contents in series.items():
                if Path(rel).parent.name == repo:
                    path = tmp_path / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(contents)
                    files.append(path)
        assert patches.check_series(root, sha, files) != patches.git(
            root, "rev-parse", "HEAD^{tree}"
        )


@pytest.mark.skipif(
    not (ALIGNED_ROOT / "upstream/tt-metal/.git").exists(), reason="requires aligned bootstrap"
)
def test_overlay_against_actual_sources(tmp_path, monkeypatch):
    for key in ("TT_METAL_RUNTIME_ROOT", "TT_PJRT_PLUGIN_DIR", "TTMLIR_DISABLE_MOCK_DEVICE"):
        monkeypatch.delenv(key, raising=False)
    metal = ALIGNED_ROOT / "upstream/tt-metal"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "soc_descriptor.yaml").write_bytes(
        (metal / "tt_metal/soc_descriptors/blackhole_140_arch.yaml").read_bytes()
    )
    cfg = {
        "stack": "aligned",
        "noc": True,
        "optimizations": {"optimization_level": 2},
        "simulator_sha256": crank_stack.BLACKHOLE_SHA256,
    }
    op_model.prepare_runtime(tmp_path, cfg, metal)
    assert cfg["op_model"]["grid_xy"] == [13, 10]
    assert cfg["noc_firmware"]["original_sha256"] == firmware.ALIGNED_BRISC_SHA256
    patched = (inputs / "brisc.cc").read_text()
    assert patched.rindex("RUN_MSG_DONE") > patched.index("Host dispatch: the BRISC-FW")
    assert digest(metal / firmware.BRISC) == firmware.ALIGNED_BRISC_SHA256
