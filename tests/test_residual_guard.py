"""Check standard CNN fixes, historical identities and the remaining candidates."""

import hashlib
import subprocess

import pytest

from profiler import patches
from profiler.api import resolve_job
from profiler.campaign import validate
from profiler.config import TOLERANCES
from profiler.patches import read_series
from profiler.scheduler import serial_training, worker_count
from tt_trace.artifacts import WORKSPACE, load, save

MATMUL = patches.standard_fix("tt-metal", "06-matmul-tiles.patch")
SHARD_FIXES = {
    "sharded-readback": ("tt-mlir", "07-sharded-readback.patch"),
    "shard-grid": ("tt-mlir", "08-shard-grid.patch"),
    "reduction-shards": ("tt-metal", "07-reduction-shards.patch"),
}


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


@pytest.mark.parametrize(
    "name",
    [
        "residual-guard",
        "p2-residual-guard",
        "bf16-roundtrip",
        "matmul-tiles",
        "layout-safety",
        *SHARD_FIXES,
        "tracy-env-init",
        "conv-padding-order",
        "conv-halo-capacity",
        "conv-sliced-weight-packing",
    ],
)
def test_promoted_names_require_original_snapshot(name, tmp_path):
    catalog = patches.patch_catalog()
    assert name not in catalog["candidate_patches"]
    assert not (WORKSPACE / "patches/candidates" / name).exists()
    with pytest.raises(ValueError, match="standard fix"):
        patches.local_set(name)
    with pytest.raises(ValueError, match="standard fix"):
        patches.import_patch(name, "tt-mlir", WORKSPACE / "README.md")
    suite = standard_suite(tmp_path, "validation")
    with pytest.raises(ValueError, match="standard fix"):
        resolve_job({**suite, "performance_patches": [name]}, tmp_path)


def test_standard_guards_include_regressions(tmp_path):
    fixes = patches.patch_catalog()["standard_fixes"]
    for file, regression in (
        ("tt-mlir/06-bf16-roundtrip.patch", "preserve_bf16_roundtrip.mlir"),
        ("tt-metal/06-matmul-tiles.patch", "test_matmul_rejects_incomplete_output_tiles"),
        ("tt-mlir/07-sharded-readback.patch", "@partial_matrix"),
        ("tt-metal/07-reduction-shards.patch", "test_sum_height_small_grids"),
        ("tt-metal/07-reduction-shards.patch", "test_squeeze_tiled_width_shards"),
        ("tt-mlir/09-conv-padding-order.patch", "OpModelTest, Conv2dPaddingOrder"),
        ("tt-mlir/10-conv-halo-capacity.patch", "halo_batch.mlir"),
    ):
        assert file in fixes
        patch = patches.standard_fix(*file.split("/"))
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
            patch.write_text(f"--- a/file\n+++ b/file\n@@ -1 +1 @@\n-old\n+saved {name}\n")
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
    assert [v.splitlines()[-1] for v in files.values()] == [
        b"+saved residual-guard",
        b"+saved bf16-roundtrip",
    ]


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
        assert not suite.get("performance_patches")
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
        assert not suite.get("performance_patches")
        for p in suite["profiles"]:
            assert (p["experiment"] == "resnet18") == (key == "resnet18")
            assert (p["warmup"], p["steps"]) == (0, 1)
            assert any(
                {**r, "variant": p["variant"], "warmup": 0, "steps": 1} == p for r in reference
            )


@pytest.mark.parametrize(
    "name,experiment,variant",
    [("matmul-tiles", "alexnet", "infer"), ("sharded-readback", "residual_cnn", "train")],
)
def test_layout_presets_match_original_cases(tmp_path, name, experiment, variant):
    preset = load(WORKSPACE / f"benchmarks/presets/{name}.json")
    control = resolve_job(preset, tmp_path)
    assert not control.suite.get("performance_patches") and preset["workers"] == 1
    (profile,) = control.profiles
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/layout-safety-validation.json", tmp_path)
    (reference,) = (
        p
        for p in stages["affected"]["profiles"]
        if p["experiment"] == experiment and p["variant"] == variant
    )
    # The profiler buffer size is valid only with timing or NoC enabled.
    reference.pop("profiler_program_support_count", None)
    assert profile.preset() == {**reference, "noc": False, "device_timing": False}


def original_fix(repo, filename):
    old = next((WORKSPACE / "patches/archive/fixes").glob(f"*/{repo}/{filename}"), None)
    return old or patches.standard_fix(repo, filename)


def shard_snapshot_files():
    # File names and byte lengths from 771b49dc, before concatenating each set.
    parts = {
        "sharded-readback": [
            ("01-untilize-readback.patch", 5124),
            ("02-test-matrix-reads.patch", 2397),
        ],
        "shard-grid": [
            ("02-reject-overflowing-grid.patch", 2639),
            ("03-test-grid-axes.patch", 1635),
        ],
        "reduction-shards": [
            ("01-reduce-height-shards.patch", 4098),
            ("02-preserve-vector-padding.patch", 2760),
            ("03-test-small-grids.patch", 2178),
        ],
    }
    files = {}
    for name, (repo, patch) in SHARD_FIXES.items():
        data = original_fix(repo, patch).read_bytes()
        for filename, length in parts[name]:
            files[f"{name}/{repo}/{filename}"], data = data[:length], data[length:]
        assert not data
    return files


@pytest.mark.parametrize(
    "name,repo,standard,original,series_hash",
    [
        (
            "tracy-env-init",
            "tt-xla",
            "02-tracy-env-init.patch",
            "01-initialize-before-pjrt.patch",
            "af813914fd26eef493942283c5ada91f5f6e9544b89c846993fbc9f09b9e6541",
        ),
        (
            "conv-padding-order",
            "tt-mlir",
            "09-conv-padding-order.patch",
            "01-preserve-conv-padding.patch",
            "a40f13cd5cf74ac576fbe343b498769fd890885b9e266997ff18aea2dffe3e60",
        ),
        (
            "conv-halo-capacity",
            "tt-mlir",
            "10-conv-halo-capacity.patch",
            "01-split-cross-image-halos.patch",
            "17b6b5779eb6218667a341f81f098e8a02398f395aa91eb44707e2dc0d540987",
        ),
    ],
)
def test_promoted_candidate_snapshot(tmp_path, name, repo, standard, original, series_hash):
    data = original_fix(repo, standard).read_bytes()
    files = {f"{name}/{repo}/{original}": data}
    check_snapshot(tmp_path, [name], files, False, series_hash)


def test_sliced_convolution_preserves_timed_snapshot(tmp_path):
    # dc6cf370 and 5284537d used this order and identical patch bytes.
    files = {
        "conv-halo-capacity/tt-mlir/01-split-cross-image-halos.patch": patches.standard_fix(
            "tt-mlir", "10-conv-halo-capacity.patch"
        ).read_bytes(),
        "conv-sliced-weight-packing/tt-metal/01-sliced-input-layout.patch": patches.standard_fix(
            "tt-metal", "08-conv-sliced-weight-packing.patch"
        ).read_bytes(),
    }
    check_snapshot(
        tmp_path,
        ["conv-halo-capacity", "conv-sliced-weight-packing"],
        files,
        False,
        "b5ed951bf596b0e4480fe27ae9a65ec1571d2a19b31bf9ae1beb9ea23d425536",
    )


@pytest.mark.parametrize(
    "names,legacy",
    [
        (["layout-safety"], False),
        (["layout-safety"], True),
        (["matmul-tiles"], False),
        (list(SHARD_FIXES), False),
    ],
)
def test_shard_fixes_preserve_original_snapshots(tmp_path, names, legacy):
    files = shard_snapshot_files()
    if names == ["layout-safety"] or names == ["matmul-tiles"]:
        name = names[0]
        originals = {f"{name}/tt-metal/01-reject-empty-matmul-tiles.patch": MATMUL.read_bytes()}
        if name == "layout-safety":
            for path in (
                "sharded-readback/tt-mlir/01-untilize-readback.patch",
                "shard-grid/tt-mlir/02-reject-overflowing-grid.patch",
            ):
                originals[f"{name}/{path.split('/', 1)[1]}"] = files[path]
        files = originals
    series_hash = None
    if names == ["matmul-tiles"]:
        series_hash = "862d21f07e55a28754e0636b2aec87fe95ab04c0a52b47c9eb85a73380ea2652"
    elif names == list(SHARD_FIXES):
        series_hash = "59f6e80b93560cce3488cad78faf7baeab33d221705326800595b79079f72084"
    check_snapshot(tmp_path, names, files, legacy, series_hash)


def check_snapshot(tmp_path, names, files, legacy, series_hash):
    folder = tmp_path / "suites/original"
    manifest = []
    for path, contents in files.items():
        manifest.append({"path": path, "sha256": hashlib.sha256(contents).hexdigest()})
        dest = folder / "patches" / ("performance" if legacy else "candidates") / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(contents)
    info = {"sets": names, "files": manifest, "sha256": patches.fingerprint(manifest)}
    if series_hash:
        assert info["sha256"] == series_hash
    provenance = {"performance_patches": info}
    if not legacy:
        provenance["patch_categories"] = dict.fromkeys(names, "candidate")
    save(folder / "suite.json", {"suite_id": folder.name, "provenance": provenance})
    ref = {"suite": folder.name, "sha256": info["sha256"]}
    kinds = {}
    saved, data = read_series({"patches": names, "patch_snapshot": ref}, tmp_path, kinds=kinds)
    assert saved == info and kinds == dict.fromkeys(names, "candidate")
    assert data == files
