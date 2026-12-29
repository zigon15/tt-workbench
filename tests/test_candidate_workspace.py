"""Candidate routing, provenance and cross-store safety without device execution."""

from types import SimpleNamespace

import pytest

from profiler import build_cache, jobs, patches, workspace
from profiler.cli import parser
from tt_trace.artifacts import resolve_run, resolve_suite, save
from tt_trace.campaigns import store_path
from tt_trace.layout import output_paths, read_stores, run_store


@pytest.fixture
def stores(tmp_path):
    (tmp_path / ".tt-workbench").write_text("main\ncandidate\nbench\n")
    return tmp_path / "output/runs", tmp_path / "output/experiments"


def test_checkout_name_does_not_select_experiments(stores, tmp_path, monkeypatch):
    root = tmp_path / "candidate"
    root.mkdir()
    (root / ".git").touch()
    monkeypatch.setattr(workspace, "WORKSPACE", root)
    monkeypatch.setattr(jobs, "WORKSPACE", root)
    assert workspace.isolated_default()
    assert output_paths(root) == (tmp_path / "output", tmp_path / "output")
    assert run_store(root) == "runs"
    assert run_store(tmp_path / "main") == run_store(tmp_path / "bench") == "runs"
    args = parser().parse_args(["suite", "--models", "tiny_mlp", "--backend", "ttsim"])
    assert workspace.use_managed(args)
    suite = {"name": "trial", "baseline": "old"}
    campaign = SimpleNamespace(spec={"tier": "focus"}, folder=root)
    info = jobs.capture_context(stores[1], {"branch": "candidate"}, suite, campaign)
    assert info == {
        "workspace": "candidate",
        "source_branch": "candidate",
        "purpose": "candidate",
        "tier": "focus",
        "investigation": "trial",
        "control": "old",
    }
    monkeypatch.setattr(jobs, "WORKSPACE", tmp_path / "bench")
    monkeypatch.setattr(workspace, "origin", lambda: "main")
    info = jobs.capture_context(stores[0], {}, suite, campaign)
    assert info["purpose"] == "benchmark" and info["source_branch"] == "main"
    assert jobs.capture_context(stores[0], {}, suite, None)["purpose"] == "diagnostic"


def test_read_both_stores_and_protect_builds(stores, tmp_path):
    runs, experiments = stores
    assert read_stores(tmp_path / "custom") == (tmp_path / "custom",)
    for store in stores:
        folder = store / "suites" / "baseline"
        run = folder / "models/tiny_mlp"
        run.mkdir(parents=True)
        save(run / "manifest.json", {})
        save(
            folder / "suite.json",
            {"status": "queued", "provenance": {"performance_stack": store.name}},
        )
        if store == runs:
            assert resolve_run(experiments, "baseline:tiny_mlp") == run
            assert resolve_suite(experiments, "baseline") == folder
            with pytest.raises(ValueError, match="Unknown suite"):
                resolve_suite(experiments, "baseline", linked=False)
    assert {"runs", "experiments"} <= build_cache.references(runs)[0]
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_suite(runs, "baseline")
    with pytest.raises(ValueError, match="found 2"):
        resolve_run(runs, "baseline:tiny_mlp")
    assert resolve_run(runs, run) == run
    campaign = runs / "campaigns" / "control"
    campaign.mkdir(parents=True)
    assert store_path(experiments, "campaigns", "control", linked=True) == campaign
    with pytest.raises(ValueError, match="Unknown"):
        store_path(experiments, "campaigns", "control")


def test_linked_store_rejected(stores, tmp_path):
    runs, experiments = stores
    runs.mkdir(parents=True)
    experiments.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Linked run store"):
        read_stores(runs)


def test_store_selection_without_sibling_checkouts(stores, tmp_path, monkeypatch):
    (tmp_path / ".tt-workbench").write_text("main\n")
    runs, experiments = stores
    monkeypatch.setattr(workspace, "SHARED_OUTPUT", runs.parent)
    assert read_stores(runs) == stores
    assert workspace.store_for(runs, True) == experiments
    assert workspace.store_for(runs, False) == runs
    assert workspace.store_for(tmp_path / "custom", True) == tmp_path / "custom"
    with pytest.raises(ValueError, match="official"):
        workspace.store_for(runs, True, explicit=True)
    monkeypatch.setattr(workspace, "_session", {"explicit": False})
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "patches/performance")
    (tmp_path / "patches/candidates/test-fix").mkdir(parents=True)
    (tmp_path / "patches/performance/compiler-controls").mkdir(parents=True)
    assert workspace.selected_store(runs, [{"patches": ["test-fix"]}]) == experiments
    assert workspace._session["store"] == str(experiments)
    assert workspace.selected_store(runs, [{"patches": ["compiler-controls"]}]) == runs
