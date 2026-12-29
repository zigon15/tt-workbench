"""Check isolated backend ports and their relationship to the reference fixes."""

import subprocess

import pytest

from profiler import patches
from profiler.api import ProfileRequest, resolve_job
from profiler.provenance import ALIGNED_ROOT, CRANK_ROOT
from tt_trace.artifacts import WORKSPACE
from tt_trace.patches import ALIGNED_PORTS

PORTS = {
    "sdpa-precision-config": ("tt-mlir", "04-sdpa-config"),
    "conv-padding-queries": ("tt-mlir", "09-conv-padding-order"),
    "reduce-height-ownership": ("tt-metal", "07-reduction-shards"),
}


def port(name):
    repo, _ = PORTS[name]
    return WORKSPACE / "patches/candidates" / name / repo / f"01-{name}.patch"


@pytest.mark.parametrize("name", PORTS)
def test_port_selection_and_snapshot(tmp_path, name):
    assert PORTS.keys() == ALIGNED_PORTS
    assert name in patches.available("candidate")
    profile = ProfileRequest(backend="ttsim", stack="aligned").preset()
    suite = {"version": 1, "profiles": [profile], "patches": [name]}
    assert resolve_job(suite, tmp_path).suite["performance_patches"] == [name]
    kinds = {}
    info, files = patches.read_series(suite, tmp_path, kinds=kinds)
    assert kinds == {name: "candidate"}
    assert info["sets"] == [name]
    assert list(files.values()) == [port(name).read_bytes()]
    profile["stack"] = "reference"
    with pytest.raises(ValueError, match="requires --stack aligned"):
        resolve_job(suite, tmp_path)
    profile.update(stack="aligned", frontend="crank")
    with pytest.raises(ValueError, match="Optional patches require"):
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


@pytest.mark.parametrize("name", PORTS)
@pytest.mark.parametrize("root", [ALIGNED_ROOT, CRANK_ROOT], ids=["xla", "crank"])
def test_port_applies_independently(root, name):
    repo, _ = PORTS[name]
    source = root / "upstream" / repo
    if not (source / ".git").is_dir():
        pytest.skip("requires bootstrapped backend sources")
    head = patches.git(source, "rev-parse", "HEAD")
    tree = patches.check_series(source, head, [port(name)])
    assert tree != patches.git(source, "rev-parse", "HEAD^{tree}")
