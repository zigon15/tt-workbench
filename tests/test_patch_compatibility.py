"""Check the same patch selections through both frontend entry points."""

import pytest

from profiler import patches, tiers
from profiler.api import resolve_job
from profiler.campaign_runner import Runner
from profiler.provenance import ALIGNED_ROOT
from tt_trace.layout import xla_root


def test_existing_installation_keeps_absolute_paths(tmp_path):
    assert xla_root(tmp_path) == tmp_path / "stacks/xla"
    old = tmp_path / "stacks/aligned"
    (old / "upstream").mkdir(parents=True)
    assert xla_root(tmp_path) == old
    (tmp_path / "stacks/xla").symlink_to(old)
    with pytest.raises(ValueError, match="Linked"):
        xla_root(tmp_path)


def diff(path):
    return f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-old\n+new\n".encode()


def test_catalogue_and_selection_agree(tmp_path):
    catalog = patches.patch_catalog()
    for name, excluded in catalog["patch_compatibility"].items():
        before = catalog["patch_dependencies"].get(name)
        names = [before, name] if before else [name]
        for frontend in ("xla", "crank"):
            profile = {
                "version": 1,
                "backend": "ttsim",
                "experiment": "tiny_mlp",
                "frontend": frontend,
                "execution": "compiled",
            }
            request = {"version": 1, "profiles": [profile], "patches": names}
            if frontend in excluded:
                with pytest.raises(ValueError, match="Incompatible"):
                    resolve_job(request, tmp_path)
            else:
                assert resolve_job(request, tmp_path).suite["performance_patches"] == names


def test_compatibility_depends_on_paths_and_all_files(tmp_path, monkeypatch):
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "performance")
    file = tmp_path / "example.diff"
    file.write_bytes(diff("lib/Shared.cpp"))
    patches.import_patch("crank-shared", "tt-mlir", file, kind="candidate")
    file.write_bytes(diff("tt-crank/src/file.cpp"))
    patches.import_patch("unprefixed", "tt-mlir", file)
    allowed = patches.patch_catalog()["patch_compatibility"]
    assert allowed["crank-shared"] == {}
    assert set(allowed["unprefixed"]) == {"xla"}
    assert "tt-crank/src/file.cpp" in allowed["unprefixed"]["xla"]
    mixed = {"set/tt-mlir/a.patch": file.read_bytes(), "set/tt-xla/b.patch": diff("file")}
    assert set(patches.patch_targets(mixed)) == {"xla", "crank"}
    with pytest.raises(ValueError, match="TT-MLIR"):
        patches.patch_targets({"set/tt-mlir/a.patch": b"unparseable"})
    with pytest.raises(ValueError, match="requires --frontend crank"):
        patches.import_patch("invalid", "tt-mlir", file, frontend="xla")
    assert not (patches.PATCHES / "invalid").exists()


@pytest.mark.parametrize("old,new", [("tt-crank/path", "lib/path"), ("lib/path", "tt-crank/path")])
def test_rename_checks_both_paths(old, new):
    data = (
        f"diff --git a/{old} b/{new}\nsimilarity index 100%\nrename from {old}\nrename to {new}\n"
    )
    assert "xla" in patches.patch_targets({"set/tt-mlir/change.patch": data.encode()})


def test_both_frontends_own_controls_and_builds(tmp_path):
    names = ["aligned-native-halo"]
    spec, suites = tiers.plan(
        tmp_path, "full", patches=names, crank_patches=names, crank_execution="compiled"
    )
    assert len(spec["controls"]) == 4
    for key, control in spec["controls"].items():
        assert suites[key]["performance_patches"] == names
        assert suites[control]["performance_patches"] == []
        assert suites[control]["profiles"] == suites[key]["profiles"]
    runner = object.__new__(Runner)
    runner.stage = {"patch": "same", "source_stack": "aligned"}
    xla = runner.build_key()
    runner.stage["source_stack"] = "crank"
    assert xla != runner.build_key()


@pytest.mark.parametrize(
    "names",
    [
        ["compiler-controls", "phase4-controls"],
        ["training-forward", "ordered-gradients", "wide-forward"],
        ["matmul-activation", "attention-permute"],
        ["p1-nhwc"],
        ["memory-occupancy", "data-residency"],
        ["crank-spatial-embedding", "crank-parameter-tiling", "crank-pool-flatten"],
    ],
)
def test_optional_series_on_shared_sources(tmp_path, names):
    """Validate ordered dependencies in a temporary Git index, without building."""
    if not (ALIGNED_ROOT / "upstream/tt-metal/.git").is_dir():
        pytest.skip("requires local TT sources")
    kinds = {}
    info = patches.archive({"patches": names}, tmp_path, tmp_path, kinds=kinds)
    series = {}
    for entry in info["files"]:
        name, repo, filename = entry["path"].split("/")
        directory = patches.snapshot_directory(tmp_path, name, kinds[name])
        series.setdefault(repo, []).append(directory / repo / filename)
    for repo, paths in series.items():
        source = ALIGNED_ROOT / "upstream" / repo
        assert patches.check_series(source, patches.git(source, "rev-parse", "HEAD"), paths)
