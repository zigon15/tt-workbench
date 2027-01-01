"""Isolation, provenance and matched Workbench campaigns for the compiler uplift."""

import hashlib
import json
import shutil
import subprocess
import sys

import pytest

from profiler import build, crank_stack, firmware, op_model, patches
from profiler.api import ProfileRequest, resolve_job
from profiler.campaign import validate
from profiler.capture import manifest
from profiler.cli import parser, request_from_args
from profiler.provenance import ALIGNED_ROOT, CRANK_ROOT, digest
from tt_trace.artifacts import OUTPUT, WORKSPACE, load, save, saved_profile
from tt_trace.benchmarks import compare_metric
from tt_trace.patches import (
    ALIGNED_PROMOTED,
    aligned_fixes,
    fix_library,
)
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
        {
            "version": 1,
            "profiles": [ref.preset()],
            "patches": ["aligned-conv-blocks"],
            "patch_snapshot": {"suite": "original", "sha256": "a" * 64},
        },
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


def test_promoted_aligned_names_require_snapshots():
    profile = ProfileRequest(backend="ttsim", experiment="batchnorm_check").preset()
    suite = {"version": 1, "profiles": [profile], "patches": ["aligned-batch-mean"]}
    with pytest.raises(ValueError, match="standard aligned"):
        resolve_job(suite)
    profile["stack"] = "aligned"
    with pytest.raises(ValueError, match="standard aligned"):
        resolve_job(suite)


def test_aligned_batch_mean_isolation(tmp_path):
    _, stages = validate(WORKSPACE / "benchmarks/campaigns/alignment-mean.json", tmp_path)
    assert list(stages) == ["standard"]
    control = resolve_job(stages["standard"], tmp_path)
    assert not control.suite.get("performance_patches")
    assert [p.size for p in control.profiles] == [1, 2]
    for p in control.profiles:
        assert p.seed == 19 and p.experiment == "resnet18_final_batchnorm"
        assert p.stack == "aligned" and p.backward == "native"
        assert p.steps == 1 and not p.warmup and not p.device_timing and not p.noc


def test_aligned_costs_match_standard_layers(tmp_path):
    root = WORKSPACE / "benchmarks/campaigns"
    _, cold = validate(root / "alignment-layers.json", tmp_path)
    _, timed = validate(root / "alignment-costs.json", tmp_path)
    for stages in (cold, timed):
        assert list(stages) == ["standard"]
        assert not stages["standard"].get("performance_patches")
        assert stages["standard"]["workers"] == 1
    controls = cold["standard"]["profiles"]
    assert [p["experiment"] for p in controls] == [
        "resnet18_batchnorm",
        "resnet18_maxpool",
        "decoder_upsample",
        "resnet18_projection",
    ]
    for p in controls:
        assert p["stack"] == "aligned" and p["backward"] == "native"
        assert p["steps"] == 1 and not p["warmup"] and not p["device_timing"]
    assert timed["standard"]["profiles"] == [
        dict(p, warmup=1, steps=2, device_timing=True) for p in controls
    ]


def test_block_uses_aligned_standard_only(tmp_path):
    preset = load(WORKSPACE / "benchmarks/presets/alignment-block.json")
    job = resolve_job(preset, tmp_path)
    assert job.profiles == resolve_job({**preset, "patches": []}, tmp_path).profiles
    (profile,) = job.profiles
    assert profile.stack == "aligned" and profile.experiment == "resnet18_block"
    assert profile.size == 8 and profile.backward == "native" and not profile.device_timing
    assert not job.suite.get("performance_patches")
    standard = patches.patch_catalog()["aligned_fixes"]
    assert standard == [
        "tt-xla/01-batch-norm-wheel.patch",
        "tt-mlir/01-scatter.patch",
        "tt-mlir/03-batch-norm.patch",
        "tt-mlir/04-save-population-variance.patch",
        "tt-mlir/04-sdpa-config.patch",
        "tt-mlir/09-conv-padding-order.patch",
        "tt-metal/01-save-population-variance.patch",
        "tt-metal/01-conv-reader.patch",
        "tt-metal/04-pool-ties.patch",
        "tt-metal/02-conv-blocks.patch",
        "tt-metal/03-test-projection-gradient.patch",
        "tt-metal/05-batch-mean.patch",
        "tt-metal/07-reduction-shards.patch",
        "tt-metal/01-validate-transposed-a.patch",
        "tt-metal/01-resolve-weight-dtype.patch",
        "tt-metal/01-use-original-matmul-eligibility.patch",
        "tt-mlir/01-query-transpose-slice.patch",
        "tt-metal/02-test-dram-config.patch",
        "tt-metal/01-check-reuse-transpose-a.patch",
        "tt-metal/01-check-reuse-transpose-b.patch",
        "tt-metal/01-check-mcast-transpose-b.patch",
        "tt-metal/06-matmul-tiles.patch",
        "tt-mlir/07-sharded-readback.patch",
        "tt-mlir/10-conv-halo-capacity.patch",
        "tt-metal/08-conv-sliced-weight-packing.patch",
        "tt-mlir/01-truncate.patch",
        "tt-mlir/01-scalar.patch",
        "tt-mlir/01-index.patch",
        "tt-mlir/01-indexed-pool.patch",
        "tt-mlir/01-conv-backward.patch",
        "tt-mlir/01-erf.patch",
        "tt-mlir/06-bf16-roundtrip.patch",
        "tt-mlir/01-training.patch",
        "tt-metal/01-scatter-row.patch",
        "tt-mlir/01-mock-mesh.patch",
        "tt-mlir/01-transpose-compute.patch",
    ]
    assert not any("population-variance" in p for p in patches.patch_catalog()["standard_fixes"])


def test_named_library_keeps_the_original_series(tmp_path):
    root = WORKSPACE / "patches/fixes"
    library = fix_library(root)
    reference, aligned = library["reference"], library["aligned"]
    assert len(reference) == 21 and len(aligned) == 36
    assert list(reference) == patches.patch_catalog()["standard_fixes"]
    assert set(root.rglob("*.patch")) == set(reference.values()) | set(aligned.values())
    assert len(set(reference.values()) & set(aligned.values())) == 11
    guard = "tt-mlir/06-bf16-roundtrip.patch"
    assert reference[guard] == aligned[guard]
    assert patches.patch_catalog()["crank_fixes"] == [
        key for key in aligned if key.startswith(("tt-mlir/", "tt-metal/"))
    ]
    for series in library.values():
        for name, path in series.items():
            repo, filename = name.split("/")
            assert path.parent.name == repo and path.parent.parent.parent == root
            assert path.name in (filename, filename.replace(".patch", ".aligned.patch"))

    groups = patches.patch_catalog()["fix_sets"]
    assert {k: len(v) for k, v in groups.items()} == {"reference": 19, "aligned": 32, "crank": 31}
    assert groups["reference"]["batch-norm-running-var"] == [
        "pytorch-xla/01-batch-norm-running-var.patch",
        "tt-xla/01-batch-norm-wheel.patch",
    ]
    assert groups["aligned"]["batch-norm-running-var"] == ["tt-xla/01-batch-norm-wheel.patch"]
    assert groups["crank"] == {
        k: v for k, v in groups["aligned"].items() if k != "batch-norm-running-var"
    }
    with pytest.raises(ValueError, match="standard fix"):
        patches.import_patch("conv-blocks", "tt-metal", root / "README.md")

    # Same implementation and regression; the saved-statistics helper changes include context.
    key = "tt-metal/05-batch-mean.patch"
    assert reference[key] != aligned[key]

    def edits(path):
        return [line for line in path.read_bytes().splitlines() if line.startswith((b"+", b"-"))]

    assert edits(reference[key]) == edits(aligned[key])
    for series in (reference, aligned):
        path = tmp_path / "fixes.json"
        save(path, {key: digest(series[key])})
        assert dict(patches.referenced_fixes(path)) == {key: series[key].read_bytes()}


@pytest.mark.parametrize("stack", ["reference", "aligned"])
@pytest.mark.parametrize(
    "fault", ["path", "duplicate", "checksum", "linked", "missing", "extra", "collision", "split"]
)
def test_fix_manifest_rejects_invalid_inputs(tmp_path, stack, fault):
    root = tmp_path / "fixes"
    shutil.copytree(WORKSPACE / "patches/fixes", root)
    path = root / "series.json"
    data = json.loads(path.read_text())
    key = "tt-metal/05-batch-mean.patch"
    file = fix_library(root)[stack][key]
    if fault == "path":
        data[stack]["../" + key] = data[stack][key]
    if fault == "checksum":
        file.write_text("changed")
    if fault == "extra":
        file.with_name("unlisted.patch").write_text("extra")
    if fault in ("collision", "split"):
        dest = root / "conv-blocks/tt-metal" / file.name
        shutil.copyfile(file, dest)
        if fault == "split":
            file.unlink()
    if fault in ("linked", "missing"):
        other = tmp_path / "moved"
        file.rename(other)
        if fault == "linked":
            file.symlink_to(other)
    text = json.dumps(data)
    if fault == "duplicate":
        entry = f'"{key}": "{data[stack][key]}"'
        text = text.replace(entry, f"{entry}, {entry}")
    path.write_text(text)
    with pytest.raises(ValueError, match="fix|registered patches"):
        fix_library(root)


def test_projection_and_block_share_aligned_settings(tmp_path):
    preset = load(WORKSPACE / "benchmarks/presets/alignment-convolution.json")
    job = resolve_job(preset, tmp_path)
    assert job.suite["workers"] == 1 and not job.suite.get("performance_patches")
    projection, block = job.profiles
    assert projection.experiment == "resnet18_projection" and projection.size == 4
    assert not projection.probe_relu and block.probe_relu == "*"
    assert block.experiment == "resnet18_block" and block.size == 8
    for p in job.profiles:
        assert p.stack == "aligned" and p.tt_mode == "metadata" and p.backward == "native"
        assert p.optimizations == block.optimizations
        assert p.steps == 1 and not p.warmup and not p.device_timing and not p.noc


def test_projection_timing_uses_passing_dependencies_only(tmp_path):
    _, stages = validate(
        WORKSPACE / "benchmarks/campaigns/alignment-projection-costs.json", tmp_path
    )
    assert list(stages) == ["standard"]
    job = resolve_job(stages["standard"], tmp_path)
    assert job.suite["workers"] == 1 and not job.suite.get("performance_patches")
    (p,) = job.profiles
    assert p.experiment == "resnet18_projection" and p.size == 4
    assert p.stack == "aligned" and p.backward == "native" and not p.probe_relu
    assert p.device_timing and not p.noc and p.steps == 2 and p.warmup == 1


TRANSPOSE_FIXES = {
    "matmul-transpose-shards": ["tt-metal/01-validate-transposed-a.patch"],
    "conv-transpose-weight-dtype": ["tt-metal/01-resolve-weight-dtype.patch"],
    "conv-transpose-shard-consistency": [
        "tt-metal/01-use-original-matmul-eligibility.patch",
        "tt-mlir/01-query-transpose-slice.patch",
    ],
}


READER_FIXES = {
    "matmul-reuse-transpose-a": ["tt-metal/01-check-reuse-transpose-a.patch"],
    "matmul-reuse-transpose-b": ["tt-metal/01-check-reuse-transpose-b.patch"],
    "matmul-mcast-transpose-b": ["tt-metal/01-check-mcast-transpose-b.patch"],
}


LAYOUT_FIXES = {
    "aligned-matmul-tiles": ["tt-metal/06-matmul-tiles.patch"],
    "aligned-sharded-readback": ["tt-mlir/07-sharded-readback.patch"],
}
PACKING_FIX = {"aligned-sliced-packing": ["tt-metal/08-conv-sliced-weight-packing.patch"]}
FILTER_FIXES = {"aligned-conv-halo": ["tt-mlir/10-conv-halo-capacity.patch"]} | PACKING_FIX


@pytest.mark.parametrize(
    "selection,sha",
    [
        # 085c8084 predates the test-only L1_SMALL fixture correction.
        (TRANSPOSE_FIXES, "3c87af5f468153e69a794644bd3097404f530119fc550f17721c1dc321b53274"),
        (READER_FIXES, "71104856f0483f0f2281f3e4c8bc75392baf1e1b98908c8e615d8c863ec6fcad"),
        (LAYOUT_FIXES, "72003bc8689e2adb611779063790805984706830a8e9439f8cf9460a1afabfe2"),
        (
            LAYOUT_FIXES | FILTER_FIXES,
            "224d37e51869999fd55ebc251853d23d927eec72a86656f3a45297484848e5f0",
        ),
        (PACKING_FIX, "615b61dc3e3972760346f917561342838918825fbd24acf8050a381389fad12a"),
        # 37b39c8b: retain the original cross-repository ordering and bytes.
        (
            {
                "crank-scatter-row": ["tt-metal/01-scatter-row.patch"],
                "crank-mock-mesh": ["tt-mlir/01-mock-mesh.patch"],
                "crank-transpose-compute": ["tt-mlir/01-transpose-compute.patch"],
            },
            "98aa47007c239da36a133bbefb7c10c3a34d1b5ee40bc7516c37a65e5b414fa0",
        ),
    ],
)
def test_aligned_promotion_preserves_saved_selection(tmp_path, monkeypatch, selection, sha):
    library = fix_library(WORKSPACE / "patches/fixes")
    files = {}
    folder = tmp_path / "suites/original"
    manifest = []
    for name, ids in selection.items():
        assert name in ALIGNED_PROMOTED
        assert not (WORKSPACE / "patches/candidates" / name).exists()
        with pytest.raises(ValueError, match="standard aligned"):
            patches.read_series({"patches": [name]}, tmp_path)
        for key in ids:
            source = library["aligned"][key]
            relative = f"{name}/{key}"
            if name in LAYOUT_FIXES or name in FILTER_FIXES:
                assert source == library["reference"][key]
            else:
                assert key not in library["reference"]
                assert source == WORKSPACE / "patches/fixes" / relative
            files[relative] = source.read_bytes()
            dest = folder / "patches/candidates" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(files[relative])
            manifest.append({"path": relative, "sha256": digest(dest)})
    names = list(selection)
    assert patches.fingerprint(manifest) == sha
    info = {"sets": names, "files": manifest, "sha256": sha}
    provenance = {
        "performance_patches": info,
        "patch_categories": dict.fromkeys(names, "candidate"),
    }
    save(folder / "suite.json", {"suite_id": "original", "provenance": provenance})
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "missing/performance")
    saved = {"patches": names, "patch_snapshot": {"suite": "original", "sha256": sha}}
    assert patches.read_series(saved, tmp_path) == (info, files)


def test_layout_recovery_matches_matrix(tmp_path):
    root = WORKSPACE / "benchmarks/campaigns"
    control, original = validate(root / "model-correctness-xla.json", tmp_path)
    spec, stages = validate(root / "aligned-layout-recovery.json", tmp_path)
    assert spec["overlap"] == control["overlap"]
    expected = [
        p
        for p in original["level-1"]["profiles"]
        if p["experiment"] == "alexnet" and p["backward"] == "none"
    ]
    expected.extend(
        p for p in original["level-2-infer"]["profiles"] if p["experiment"] == "alexnet"
    )
    expected.extend(
        p
        for p in original["level-2-train"]["profiles"]
        if p["experiment"] not in ("resnet18", "alexnet")
    )
    assert len(expected) == 6
    assert [p for suite in stages.values() for p in suite["profiles"]] == expected
    for suite in stages.values():
        assert not suite["performance_patches"]
        assert not suite["fail_fast"] and suite["workers"] == 4


def test_split_cnn_snapshot(tmp_path):
    name = "aligned-cnn"
    active = set(patches.available("candidate"))
    retired = {name, "aligned-conv-fp32", "aligned-conv-partials"}
    assert not active.intersection(ALIGNED_PROMOTED | retired)
    with pytest.raises(ValueError, match="split"):
        patches.read_series({"patches": [name]}, tmp_path)
    root = WORKSPACE / "patches/archive/candidates"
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
    "name,ids,expected_hash",
    [
        (
            "aligned-batchnorm",
            [
                "tt-metal/01-save-population-variance.patch",
                "tt-mlir/03-batch-norm.patch",
                "tt-mlir/04-save-population-variance.patch",
            ],
            "d9ed2cf8b34e4edf6850033655cd3ab8131749d3ed44b0d415697e757bc5ab8d",
        ),
        (
            "aligned-pool-ties",
            ["tt-metal/04-pool-ties.patch"],
            "21d74a004eb4eb9c3cdbeb46ce977f9c96877c2dbbad81238d5a07a824d616cd",
        ),
        (
            "aligned-scatter",
            ["tt-mlir/01-scatter.patch"],
            "acfe04861d6589b7802d13ad701f62c20f954c428e4fab9efac24055addf0ad0",
        ),
        ("aligned-bn-buffers", ["tt-mlir/03-batch-norm.patch"], None),
        (
            "aligned-batch-mean",
            ["tt-metal/05-batch-mean.patch"],
            "e5d09e0af82f9bc2b4c9ef34f25fd5eca428208cd376cfff1f81a5df529b924b",
        ),
        (
            "aligned-conv-blocks",
            ["tt-metal/02-conv-blocks.patch", "tt-metal/03-test-projection-gradient.patch"],
            None,
        ),
        (
            "aligned-conv-reader",
            ["tt-metal/01-conv-reader.patch"],
            "3d212458beb131a4713b8d955f93de3e46ae3b14affd27f14ce8ba31dd788661",
        ),
    ],
)
def test_promoted_snapshot_is_self_contained(tmp_path, monkeypatch, name, ids, expected_hash):
    assert name in ALIGNED_PROMOTED
    suite = {"patches": [name]}
    folder = tmp_path / "suites/original"
    folder.mkdir(parents=True)
    assert not (WORKSPACE / "patches/candidates" / name).exists()
    with pytest.raises(ValueError, match="standard aligned"):
        patches.read_series(suite, tmp_path)
    with pytest.raises(ValueError, match="standard aligned"):
        patches.import_patch(name, "tt-mlir", WORKSPACE / "README.md")
    fixes = aligned_fixes(WORKSPACE / "patches/fixes")
    files = []
    for key in ids:
        dest = folder / "patches/candidates" / name / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fixes[key], dest)
        files.append({"path": f"{name}/{key}", "sha256": digest(dest)})
    info = {"sets": [name], "files": files, "sha256": patches.fingerprint(files)}
    if expected_hash:
        assert info["sha256"] == expected_hash
    kinds = {name: "candidate"}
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


def test_combined_aligned_promotion_keeps_patch_order_and_bytes(tmp_path, monkeypatch):
    # db2538eb and d00adc71 were captured before these sets became standard.
    names = ["aligned-conv-blocks", "aligned-batch-mean"]
    series = aligned_fixes(WORKSPACE / "patches/fixes")
    files = [
        (key, source)
        for key, source in series.items()
        if key
        in {
            "tt-metal/02-conv-blocks.patch",
            "tt-metal/03-test-projection-gradient.patch",
            "tt-metal/05-batch-mean.patch",
        }
    ]
    folder = tmp_path / "suites/original"
    manifest = []
    for (key, source), name in zip(files, [names[0], names[0], names[1]], strict=True):
        path = f"{name}/{key}"
        dest = folder / "patches/candidates" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        manifest.append({"path": path, "sha256": digest(dest)})
    sha = "e7cf8e7da24e67f4e9602a212581687e682fe4fe5ae18d256bf8ba082d8b191e"
    info = {"sets": names, "files": manifest, "sha256": sha}
    provenance = {
        "performance_patches": info,
        "patch_categories": dict.fromkeys(names, "candidate"),
    }
    save(folder / "suite.json", {"suite_id": "original", "provenance": provenance})
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "missing/performance")
    saved = {"patches": names, "patch_snapshot": {"suite": "original", "sha256": sha}}
    assert patches.read_series(saved, tmp_path)[0] == info


@pytest.mark.parametrize(
    "names,series_hash",
    [
        (["aligned-conv-fp32"], "bbd83a316e92df5e249c05951fc0724f4ccd25a681a260e98acdc0cb3a55b70a"),
        (
            ["aligned-conv-reader", "aligned-conv-blocks", "aligned-conv-partials"],
            "cc1922e07eb13112e42e50e39d243673f4d86b7ad8a2e185bafa5cb95e569359",
        ),
    ],
)
def test_archived_convolution_snapshots(tmp_path, names, series_hash):
    retired = names[-1]
    with pytest.raises(ValueError, match="Retired patch set"):
        patches.local_set(retired)
    with pytest.raises(ValueError, match="Retired patch set"):
        patches.import_patch(retired, "tt-metal", WORKSPACE / "README.md")
    root = WORKSPACE / "patches"
    folder = tmp_path / "suites/original"
    manifest = []
    for name in names:
        source = root / ("archive/candidates" if name == retired else "candidates") / name
        if name in ("aligned-conv-reader", "aligned-conv-blocks"):
            # The packed-gradient regression was added after this capture.
            key = (
                "tt-metal/01-conv-reader.patch"
                if name == "aligned-conv-reader"
                else "tt-metal/02-conv-blocks.patch"
            )
            entries = {key: aligned_fixes(root / "fixes")[key].read_bytes()}
        elif (source / "fixes.json").exists():
            entries = dict(patches.referenced_fixes(source / "fixes.json"))
        else:
            entries = {
                str(p.relative_to(source)): p.read_bytes() for p in sorted(source.glob("*/*.patch"))
            }
        for path, data in entries.items():
            dest = folder / "patches/candidates" / name / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            manifest.append({"path": f"{name}/{path}", "sha256": digest(dest)})
    info = {"sets": names, "files": manifest, "sha256": series_hash}
    provenance = {
        "performance_patches": info,
        "patch_categories": dict.fromkeys(names, "candidate"),
    }
    save(folder / "suite.json", {"suite_id": "original", "provenance": provenance})
    suite = {"patches": names, "patch_snapshot": {"suite": "original", "sha256": series_hash}}
    assert patches.read_series(suite, tmp_path)[0] == info


def test_candidate_rejects_changed_or_escaping_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "performance")
    file = tmp_path / "fixes/example/tt-metal/01-example.patch"
    file.parent.mkdir(parents=True)
    file.write_text("original")
    (file.parent.parent / "README.md").write_text("guide")
    ids = {"tt-metal/01-example.patch": digest(file)}
    save(tmp_path / "fixes/series.json", {"reference": ids, "aligned": ids})
    path = tmp_path / "fixes.json"
    save(path, {"tt-metal/01-example.patch": digest(file)})
    file.write_text("edited")
    with pytest.raises(ValueError, match="changed"):
        list(patches.referenced_fixes(path))
    file.write_text("original")
    save(path, {"tt-metal/../01-example.patch": digest(file)})
    with pytest.raises(ValueError, match="Invalid"):
        list(patches.referenced_fixes(path))


def test_linked_fix_folder_cannot_enter_catalog_or_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "performance")
    repo = tmp_path / "fixes"
    repo.mkdir(parents=True)
    other = tmp_path / "other"
    other.mkdir()
    (other / "tt-metal").mkdir()
    file = other / "tt-metal/01-guard.patch"
    file.write_text("guard")
    (other / "README.md").write_text("test guard")
    (repo / "01-guard").symlink_to(other)
    ids = {"tt-metal/01-guard.patch": digest(file)}
    save(tmp_path / "fixes/series.json", {"reference": ids, "aligned": ids})
    with pytest.raises(ValueError, match="linked"):
        patches.patch_catalog()
    path = tmp_path / "fixes.json"
    save(path, {"tt-metal/01-guard.patch": digest(file)})
    with pytest.raises(ValueError, match="linked"):
        list(patches.referenced_fixes(path))


@pytest.mark.parametrize(
    "stack,root", [("reference", OUTPUT), ("aligned", ALIGNED_ROOT), ("crank", CRANK_ROOT)]
)
def test_promoted_series_against_actual_sources(stack, root):
    if not (root / "upstream/tt-metal/.git").exists():
        pytest.skip(f"requires {stack} bootstrap")
    subprocess.run(
        [sys.executable, "-B", "scripts/bootstrap.py", "--stack", stack, "--check"],
        cwd=WORKSPACE,
        check=True,
    )


@pytest.mark.skipif(
    not (ALIGNED_ROOT / "upstream/tt-metal/.git").exists(), reason="requires aligned bootstrap"
)
@pytest.mark.parametrize("level", [0, 1, 2])
def test_overlay_against_actual_sources(tmp_path, monkeypatch, level):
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
        "optimizations": {"optimization_level": level},
        "simulator_sha256": crank_stack.BLACKHOLE_SHA256,
    }
    op_model.prepare_runtime(tmp_path, cfg, metal)
    assert cfg["op_model"]["grid_xy"] == [13, 10]
    assert cfg["noc_firmware"]["original_sha256"] == firmware.ALIGNED_BRISC_SHA256
    patched = (inputs / "brisc.cc").read_text()
    assert patched.rindex("RUN_MSG_DONE") > patched.index("Host dispatch: the BRISC-FW")
    assert digest(metal / firmware.BRISC) == firmware.ALIGNED_BRISC_SHA256
