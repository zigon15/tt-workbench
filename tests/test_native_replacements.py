"""Offline checks for the native replacements; never modify the installed stacks."""

import shutil
import subprocess

import pytest

from profiler import patches
from profiler.api import resolve_job
from profiler.provenance import ALIGNED_ROOT, CRANK_ROOT
from tt_trace.artifacts import WORKSPACE
from tt_trace.patches import aligned_fixes

XLA = [
    "aligned-native-matmul",
    "aligned-native-halo",
    "aligned-segmented-halo",
    "aligned-native-readback",
]
CRANK = ["crank-native-scatter"]


def test_segmented_halo_geometry(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a host C++ compiler")
    candidate = patches.libraries()["candidate"] / "aligned-segmented-halo/tt-metal"
    header = "ttnn/cpp/ttnn/operations/conv/conv2d/halo_segments.hpp"
    subprocess.run(
        ["git", "apply", f"--include={header}", candidate / "01-segmented-halo.patch"],
        cwd=tmp_path,
        check=True,
    )
    binary = tmp_path / "test_segmented_halo"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            tmp_path / "ttnn/cpp",
            candidate / "tests/test_segmented_halo.cpp",
            "-o",
            binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True)


def test_frontend_and_dependency_selection(tmp_path):
    assert set(XLA + CRANK) <= set(patches.available("candidate"))
    profile = {"version": 1, "backend": "ttsim", "experiment": "tiny_mlp"}

    def resolve(names, **options):
        return resolve_job(
            {"version": 1, "profiles": [{**profile, **options}], "patches": names}, tmp_path
        )

    assert resolve(XLA).suite["performance_patches"] == XLA
    assert (
        resolve(CRANK, frontend="crank", execution="compiled").suite["performance_patches"] == CRANK
    )
    with pytest.raises(ValueError, match="requires --candidate aligned-native-halo"):
        resolve(["aligned-segmented-halo"])
    with pytest.raises(ValueError, match="stack"):
        resolve(XLA, stack="reference")
    for frontend in ("xla", "crank"):
        job = resolve(XLA + CRANK, frontend=frontend, execution="compiled")
        assert job.suite["performance_patches"] == XLA + CRANK
        with pytest.raises(ValueError, match="requires --candidate"):
            resolve(["aligned-segmented-halo", "aligned-native-halo"], frontend=frontend)
    for name in ("crank-parameter-tiling", "crank-spatial-embedding", "crank-pool-flatten"):
        with pytest.raises(ValueError, match="--frontend crank"):
            resolve([name])
        resolve([name], frontend="crank")
    with pytest.raises(ValueError, match="targets TT-XLA"):
        resolve(["compiler-controls"], frontend="crank")


@pytest.mark.parametrize("root", [ALIGNED_ROOT, CRANK_ROOT], ids=["xla", "crank"])
@pytest.mark.parametrize(
    "repo,names,removed",
    [
        (
            "tt-metal",
            XLA + CRANK,
            {
                "01-scatter-row.patch",
                "01-validate-transposed-a.patch",
                "01-check-reuse-transpose-a.patch",
                "01-check-reuse-transpose-b.patch",
                "01-check-mcast-transpose-b.patch",
            },
        ),
        (
            "tt-mlir",
            XLA + CRANK,
            {"07-sharded-readback.patch", "10-conv-halo-capacity.patch"},
        ),
    ],
    ids=["metal", "mlir"],
)
def test_private_tree_replaces_only_matching_fixes(
    root, repo, names, removed, tmp_path, monkeypatch
):
    source = root / "upstream" / repo
    if not (source / ".git").is_dir():
        pytest.skip("requires the local aligned backend")
    monkeypatch.syspath_prepend(str(WORKSPACE / "scripts"))
    import bootstrap

    pin = next(row[2] for row in bootstrap.aligned_entries() if row[0] == repo)
    standard = {
        key.split("/")[1]: path
        for key, path in aligned_fixes(WORKSPACE / "patches/fixes").items()
        if key.startswith(repo + "/")
    }
    assert removed <= standard.keys()
    kinds = {}
    info = patches.archive({"patches": names}, tmp_path, tmp_path, kinds=kinds)
    assert kinds == dict.fromkeys(names, "candidate")
    series = []
    for entry in info["files"]:
        name, target, filename = entry["path"].split("/")
        if target == repo:
            series.append(patches.snapshot_directory(tmp_path, name, kinds[name]) / repo / filename)
    actual = patches.check_series(source, patches.git(source, "rev-parse", "HEAD"), series)
    # Independently assemble from the upstream pin with the old fixes omitted.
    expected = [path for key, path in standard.items() if key not in removed]
    expected.extend(path for path in series if path.name != "00-restore-base.patch")
    assert actual == bootstrap.patched_tree(source, pin, expected, check_only=True)
