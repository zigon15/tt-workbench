"""Verify Crank's build receipt without a compiler, network or simulator."""

import sys

import pytest

from profiler import crank_stack
from tt_trace.artifacts import load


def test_receipt_tracks_compiler_and_patch_identity(tmp_path, monkeypatch):
    record = tmp_path / "build/profile-stack.json"
    monkeypatch.setattr(crank_stack, "RECORD", record)
    sources = {name: {"commit": name, "tree": "tree"} for name in ("tt-mlir", "tt-metal")}
    repos = {name: {"commit": name, "dirty": False} for name in sources}
    identity = {
        "sources": sources,
        "artifacts": {"libTTMLIRCompiler.so": "original"},
        "standard_fixes": [{"path": "first", "sha256": "a"}, {"path": "second", "sha256": "b"}],
    }
    monkeypatch.setattr(crank_stack, "build_record", lambda: identity)
    with pytest.raises(ValueError, match="Missing verified"):
        crank_stack.crank_build(repos)
    assert crank_stack.install_crank([sys.executable, "-c", "pass"]) == 0
    assert load(record) == crank_stack.crank_build(repos) == identity
    for field, value in (("dirty", True), ("commit", "different")):
        with pytest.raises(ValueError, match="sources changed"):
            crank_stack.crank_build({**repos, "tt-mlir": {**repos["tt-mlir"], field: value}})
    identity["standard_fixes"].reverse()
    with pytest.raises(ValueError, match="artifacts changed"):
        crank_stack.crank_build(repos)
    identity["standard_fixes"].reverse()
    identity["artifacts"]["libTTMLIRCompiler.so"] = "replaced"
    with pytest.raises(ValueError, match="artifacts changed"):
        crank_stack.crank_build(repos)
    assert crank_stack.install_crank([sys.executable, "-c", "raise SystemExit(1)"]) == 1
    assert not record.exists()


def test_source_check_failure_is_fatal(monkeypatch, tmp_path):
    monkeypatch.setattr(crank_stack, "WORKSPACE", tmp_path)
    with pytest.raises(ValueError, match="TT-Crank source verification failed"):
        crank_stack.source_identity()
