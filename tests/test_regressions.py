"""Exercise the standalone checker without requiring a TT stack."""

import os
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from profiler import regressions as reg
from profiler.cli import parser
from profiler.patches import fingerprint
from tt_trace.artifacts import WORKSPACE, load, save


def test_snapshot_and_test_selection():
    cli = parser()
    args = cli.parse_args(["regressions", "--experiment", "suite"])
    assert reg.workspace.use_managed(args)
    with pytest.raises(ValueError, match="--local"):
        reg.workspace.use_managed(cli.parse_args(["regressions", "suite", "--local"]))
    assert len(reg.selection(reg.CHECKS, None)) == 9
    assert len(reg.selection(reg.CHECKS, "operator")) == 5
    assert reg.selection(["aligned-native-readback"], None) == [("compiler", "sharded_readback")]
    with pytest.raises(ValueError, match="No matching"):
        reg.selection(["aligned-native-halo"], "operator")


def test_compiler_mock_does_not_inherit_simulator_dispatch(tmp_path):
    # Inspect the environment at the FileCheck entry point without a TT build.
    python = tmp_path / "python3"
    python.write_text("#!/bin/sh\nenv\n")
    python.chmod(0o755)
    simulator = ("TT_METAL_SIMULATOR", "TT_METAL_SIMULATOR_HOME", "TT_METAL_SLOW_DISPATCH_MODE")
    env = dict.fromkeys(simulator, "1")
    env.update(PATH=f"{tmp_path}:{os.defpath}", STACK_OUTPUT="/stack")
    result = subprocess.run(
        ["bash", WORKSPACE / "scripts/regressions.sh", "compiler", "halo_native"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "TT_METAL_HOME=/stack/upstream/tt-metal" in result.stdout.splitlines()
    assert all(f"{key}=" not in result.stdout for key in simulator)


def test_filecheck_invocations(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(WORKSPACE / "scripts"))
    import filecheck

    test = tmp_path / "test.mlir"
    test.write_text(
        '// RUN: ttmlir-opt --ttcore-register-device="system-desc-path=%system_desc_path%" '
        "%s | FileCheck %s\n"
        '// RUN: ttmlir-opt --ttir-to-ttir-decomposition="config=cpu-fallback" '
        "%s | FileCheck %s --check-prefix=CPU\n"
    )
    native, cpu = filecheck.commands(test)
    assert native[0] == [
        "ttmlir-opt",
        "--ttcore-register-device=mock-system-desc-arch=blackhole",
        str(test),
    ]
    assert cpu[1] == ["FileCheck", str(test), "--check-prefix=CPU"]
    test.write_text("// RUN: echo pass | FileCheck %s")
    with pytest.raises(ValueError, match="Unsupported"):
        list(filecheck.commands(test))


@pytest.mark.parametrize("xml", ["<skipped/>", "<failure/>", "<error/>", ""])
def test_pytest_evidence(tmp_path, xml):
    path = tmp_path / "results.xml"
    path.write_text(f'<testsuite><testcase name="case">{xml}</testcase></testsuite>')
    assert reg.operator_result(path)["passed"] == (not xml)
    path.write_text("<testsuite/>")
    assert not reg.operator_result(path)["passed"]


def test_failed_collection_is_not_an_operator_case(tmp_path):
    path = tmp_path / "results.xml"
    path.write_text('<testsuite><testcase name=""><error/></testcase></testsuite>')
    assert reg.operator_result(path) == {"tests": 0, "failed": ["collection"], "passed": False}


@pytest.fixture
def suite(tmp_path, monkeypatch):
    folder = tmp_path / "suites/test"
    folder.mkdir(parents=True)
    tree = dict.fromkeys(reg.STACK, "abc")
    image = "b" * 64
    base = {"image": image}
    info = {"sha256": "a" * 64, "sets": ["aligned-native-halo"], "files": []}
    key = fingerprint({"inputs": base, "patches": info["sha256"]})
    root = tmp_path / key
    (root / "build").mkdir(parents=True)
    inputs = dict(base, performance_patches=info, patched_trees=tree)
    record = {"performance_stack": key, "inputs": inputs, "artifacts": {"binary": "123"}}
    lock = root / "upstream/tt-xla/build/aligned-requirements.lock"
    lock.parent.mkdir(parents=True)
    lock.touch()
    record["environment_sha256"] = reg.digest(lock)
    for path in (
        "upstream/tt-mlir/build/bin/ttmlir-opt",
        f"{reg.INSTALL}/tt-metal/ttnn/ttnn/_ttnn.so",
    ):
        (root / path).parent.mkdir(parents=True)
        (root / path).touch()
    save(root / "build/profile-stack.json", record)
    save(folder / "build.json", record)
    p = {
        **inputs,
        "build_id": fingerprint(record),
        "performance_stack": key,
        "frontend": "xla",
        "stack": "aligned",
        "runtime": "source",
        "isolation": {"snapshot_id": "suite", "source_sha256": "source"},
    }
    save(folder / "suite.json", {"suite_id": "test", "status": "completed", "provenance": p})
    monkeypatch.setattr(reg.build, "stack_root", lambda _: root)
    monkeypatch.setattr(reg.build, "artifacts", lambda _: record["artifacts"])
    monkeypatch.setattr(reg.build, "image_id", lambda _: image)
    monkeypatch.setattr(reg.patches, "verify_stack", lambda *_: None)
    monkeypatch.setattr(reg.patches, "read_series", lambda *_, **kwargs: None)
    monkeypatch.setattr(reg.Store, "verify", lambda *_: {"source_sha256": "source"})
    monkeypatch.setattr(reg.Store, "metadata", lambda *_: (None, {}))
    return folder


def test_crank_geometry_uses_its_own_private_build(suite, monkeypatch):
    from profiler import crank_stack

    meta = load(suite / "suite.json")
    p = meta["provenance"]
    root = reg.build.stack_root(p)
    record = load(suite / "build.json")
    (root / "image.id").write_text(p["image"])
    lock = root / "requirements.lock"
    lock.touch()
    record.update(image=p["image"], requirements=reg.digest(lock))
    record["inputs"]["performance_patches"]["sets"].append("aligned-segmented-halo")
    record["inputs"]["patched_trees"] = dict.fromkeys(reg.CRANK_REPOS, "abc")
    p.update(record["inputs"], runtime="crank", frontend="crank", build_id=fingerprint(record))
    save(suite / "suite.json", meta)
    save(suite / "build.json", record)
    save(root / "build/profile-stack.json", record)
    monkeypatch.setattr(crank_stack, "artifacts", lambda _: record["artifacts"])
    monkeypatch.setattr(
        reg.Store,
        "metadata",
        lambda *_: (None, {reg.HOST_TEST: {"sha256": reg.digest(WORKSPACE / reg.HOST_TEST)}}),
    )
    assert reg.verified_build(suite, "host")[2] == [("host", "segmented_halo")]
    with pytest.raises(ValueError, match="ttmlir-opt"):
        reg.verified_build(suite, None)
    lock.write_text("changed")
    with pytest.raises(ValueError, match="identity"):
        reg.verified_build(suite, "host")


def test_refuse_changed_build_and_sources(suite, monkeypatch):
    monkeypatch.setattr(reg.build, "artifacts", lambda _: {})
    with pytest.raises(ValueError, match="identity"):
        reg.verified_build(suite, None)
    meta = load(suite / "suite.json")
    meta["source_changed"] = True
    save(suite / "suite.json", meta)
    with pytest.raises(ValueError, match="private aligned"):
        reg.verified_build(suite, None)


def test_reject_mismatched_suite_snapshot(suite, monkeypatch):
    monkeypatch.setattr(reg.Store, "verify", lambda *_: {"source_sha256": "other"})
    with pytest.raises(ValueError, match="source identity"):
        reg.verified_build(suite, None)


def test_locked_attempts_keep_failures(suite, monkeypatch):
    locked = False

    @contextmanager
    def lock(tt):
        nonlocal locked
        assert tt
        locked = True
        yield
        locked = False

    def stage(folder, command, *args, **kwargs):
        assert locked and "--read-only" in command and "--network=none" in command
        assert any(str(arg).endswith(":/stack:ro") for arg in command)
        if command[-1] == "halo_batch":
            raise RuntimeError("FileCheck failed")

    monkeypatch.setattr(reg.build, "build_lock", lock)
    monkeypatch.setattr(reg.workspace, "current", lambda: {"snapshot_id": "runner"})
    monkeypatch.setattr(reg.workspace, "retain", lambda _: None)
    monkeypatch.setattr(reg.workspace, "destination", str)
    monkeypatch.setattr(reg, "memory_budget", lambda: 6)
    monkeypatch.setattr(reg, "run_stage", stage)
    args = SimpleNamespace(output=suite.parent.parent, suite_id=suite.name, only=None)
    for _ in range(2):
        assert reg.command(args, None) == 2
    attempts = list((suite / "regressions").glob("*/report.json"))
    assert len(attempts) == 2
    data = load(attempts[0])
    assert data["status"] == "failed"
    assert data["runner_snapshot"] == "runner" and data["suite_snapshot"] == "suite"
    assert [row["passed"] for row in data["checks"]] == [False, True]
    assert load(suite / "suite.json")["status"] == "completed"
    assert not locked
