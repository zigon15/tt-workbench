"""Check shared backend ports and the exact archived candidate selections."""

import subprocess

import pytest

from profiler import patches
from profiler.api import ProfileRequest, resolve_job
from profiler.provenance import digest
from tt_trace.artifacts import WORKSPACE, save
from tt_trace.patches import ALIGNED_PROMOTED, aligned_fixes

PORTS = {
    "sdpa-precision-config": ("tt-mlir", "04-sdpa-config"),
    "conv-padding-queries": ("tt-mlir", "09-conv-padding-order"),
    "reduce-height-ownership": ("tt-metal", "07-reduction-shards"),
}


def port(name):
    repo, stem = PORTS[name]
    return aligned_fixes(WORKSPACE / "patches/fixes")[f"{repo}/{stem}.patch"]


@pytest.mark.parametrize("name", PORTS)
def test_port_is_standard_only(tmp_path, name):
    assert name in ALIGNED_PROMOTED
    assert name not in patches.available("candidate")
    assert not (WORKSPACE / "patches/candidates" / name).exists()
    repo, stem = PORTS[name]
    assert f"{repo}/{stem}.patch" in patches.patch_catalog()["crank_fixes"]
    assert port(name).name == f"{stem}.aligned.patch"
    with pytest.raises(ValueError, match="standard aligned"):
        patches.import_patch(name, repo, port(name))
    profile = ProfileRequest(backend="ttsim", stack="aligned").preset()
    suite = {"version": 1, "profiles": [profile], "patches": [name]}
    for stack in ("reference", "aligned"):
        profile["stack"] = stack
        with pytest.raises(ValueError, match="standard aligned"):
            resolve_job(suite, tmp_path)


def edits(path):
    """Compare code and test changes independently of context and file order."""
    result = {}
    for line in path.read_text().splitlines():
        if line.startswith("diff --git "):
            file = line.split(" b/")[-1]
            result.setdefault(file, [])
        elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            result[file].append(line)
    return result


@pytest.mark.parametrize("name", PORTS)
def test_port_preserves_regressions_and_unaffected_code(tmp_path, name):
    repo, stem = PORTS[name]
    path = port(name)
    subprocess.run(["git", "apply", "--numstat", path], cwd=tmp_path, check=True)
    original = edits(patches.standard_fix(repo, f"{stem}.patch"))
    current = edits(path)
    if repo == "tt-mlir":
        assert current == original
        return
    factory = "ttnn/cpp/ttnn/operations/reduction/generic/device/reduce_op_multi_core_h_program_factory.cpp"
    tests = "tests/ttnn/unit_tests/operations/reduce/test_reduce_height_shards.py"
    old_tests = original.pop(tests)
    new_tests = current.pop(tests)
    assert new_tests[: len(old_tests)] == old_tests
    assert any("test_sum_height_matching_dram_shards" in line for line in new_tests)
    assert any("test_sum_height_interleaved_split_boundary" in line for line in new_tests)
    original.pop(factory)
    guard = "\n".join(line for line in current.pop(factory) if line.startswith("+"))
    assert "a.memory_config().is_l1() && output.memory_config().is_l1()" in guard
    assert "!rm_path && operation_attributes.num_h_slices == 1" in guard
    assert current == original


@pytest.mark.parametrize(
    "name,sha",
    [
        (
            "sdpa-precision-config",
            "0ed279cc9ec5504459e084b09595fc8710bf01ad706bc82084e26bd9e7b8f03e",
        ),
        (
            "conv-padding-queries",
            "7e4e7b6c7013bd0b240ab244bb85bb1bbe9f509885c3e05e9da949fa898905b2",
        ),
        (
            "reduce-height-ownership",
            "6991d083b63286e15aba3ce5f2f66784e1e1bc75f8dc79cfd4974a65c6d30a37",
        ),
    ],
)
def test_saved_port_selection(tmp_path, monkeypatch, name, sha):
    # 073d948f used the key matcher first. 88ccbdd4 and a1e09390 ran individually.
    folder = tmp_path / "suites/original"
    kinds = {}
    files = {}
    if name == "sdpa-precision-config":
        _, files = patches.read_series({"patches": ["attention-permute"]}, tmp_path, kinds=kinds)
    kinds[name] = "candidate"
    repo, _ = PORTS[name]
    files[f"{name}/{repo}/01-{name}.patch"] = port(name).read_bytes()
    manifest = []
    for path, data in files.items():
        owner, relative = path.split("/", 1)
        dest = patches.snapshot_directory(folder, owner, kinds[owner]) / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        manifest.append({"path": path, "sha256": digest(dest)})
    info = {"sets": list(kinds), "sha256": sha, "files": manifest}
    provenance = {"performance_patches": info, "patch_categories": kinds}
    save(folder / "suite.json", {"suite_id": "original", "provenance": provenance})
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "missing/performance")
    suite = {"patches": list(kinds), "patch_snapshot": {"suite": "original", "sha256": sha}}
    assert patches.read_series(suite, tmp_path) == (info, files)
