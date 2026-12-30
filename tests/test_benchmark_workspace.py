"""Managed benchmark launches in disposable Git checkouts without a TT installation."""

import fcntl
import json
import shutil
import sysconfig
import venv
from io import StringIO

import pytest

from profiler import build, workspace
from profiler.campaign_cli import launch
from profiler.cli import main, parser, request_from_args
from profiler.provenance import git
from tt_trace.artifacts import WORKSPACE, load, save
from tt_trace.campaigns import configuration, read_campaign
from tt_trace.layout import output_paths


def commit(root, message):
    git(root, "add", ".")
    git(root, "-c", "user.email=test@example.com", "-c", "user.name=test", "commit", "-qm", message)
    return workspace.rev_parse(root, "HEAD")


@pytest.fixture
def managed(tmp_path, monkeypatch, request):
    grouped = getattr(request, "param", None) == "grouped"
    if grouped:
        (tmp_path / ".tt-workbench").write_text("main\ndev\nbench\n")
    root = tmp_path / ("main" if grouped else "my project")
    root.mkdir()
    git(root, "init", "-q")
    (root / ".gitignore").write_text(".venv/\noutput/\n__pycache__/\n")
    (root / "uv.lock").write_text("test")
    (root / "revisions.lock").touch()
    paths = [
        "models/src",
        "projects/profiler/src",
        "packages/tt-trace/src",
        "packages/tt-topology/src",
        "packages/tt-memory/src",
        "benchmarks/presets",
        "patches/performance/compiler-controls",
    ]
    for path in paths:
        shutil.copytree(WORKSPACE / path, root / path, ignore=shutil.ignore_patterns("__pycache__"))
    save(
        root / "benchmarks/one.json",
        {
            "version": 1,
            "name": "Isolated CPU test",
            "min_free_gib": 0,
            "stages": [{"id": "one", "config": "presets/cpu-test.json"}],
        },
    )
    save(
        root / "benchmarks/presets/cpu-test.json",
        {
            "version": 1,
            "profiles": [{"version": 1, "experiment": "tiny_mlp", "steps": 1}],
        },
    )
    sha = commit(root, "test workbench")
    ws = workspace.Workspace(root)
    # Use the test environment's already installed dependencies, with the
    # editable packages imported exclusively from the snapshot.
    original = workspace.run_checked

    def provision(command, path):
        if command[0] != "uv":
            return original(command, path)
        assert "--locked" in command and path == ws.path
        if not ws.python.exists():
            venv.EnvBuilder(symlinks=True).create(ws.python.parents[1])
            site = next((ws.python.parents[1] / "lib").glob("python*/site-packages"))
            (site / "packages.pth").write_text(
                "\n".join(
                    [*(str(ws.path / folder) for folder in paths), sysconfig.get_path("purelib")]
                )
            )

    monkeypatch.setattr(workspace, "run_checked", provision)
    monkeypatch.chdir(root)
    return ws, sha


@pytest.mark.parametrize("managed", ["grouped"], indirect=True)
def test_grouped_workspace_shares_stores_and_locked_builds(managed, tmp_path):
    ws, sha = managed
    shared = tmp_path / "output"
    assert ws.path == shared / ".tt-runtime/source"
    assert output_paths(ws.root) == (shared, shared)
    assert output_paths(ws.path) == (shared, shared)
    assert output_paths(tmp_path / "dev") == (shared, shared)
    other = tmp_path / "unrelated"
    assert output_paths(other) == (other / "output", other / "output")
    with ws.acquire():
        ws.prepare(sha)
    assert ws.verify() == sha
    assert not (ws.path / ".git").exists()
    assert not (tmp_path / "bench").exists()
    assert len(workspace.git(ws.root, "worktree", "list").splitlines()) == 1


@pytest.mark.parametrize("managed", ["grouped"], indirect=True)
def test_grouped_workspace_needs_only_primary_checkout(managed, tmp_path):
    ws, _ = managed
    marker = tmp_path / ".tt-workbench"
    marker.write_text(ws.root.name + "\n")
    assert workspace.Workspace(ws.root).path == ws.path
    marker.unlink()
    marker.symlink_to(ws.root / "uv.lock")
    with pytest.raises(ValueError, match="Linked worktree layout"):
        workspace.Workspace(ws.root)


def test_prepare_reuse_lock_and_drift(managed):
    ws, sha = managed
    assert ws.status()["status"] == "absent"
    with ws.acquire():
        ws.prepare(sha)
        assert ws.status()["status"] == "busy"
        with pytest.raises(ValueError, match="busy"), ws.acquire():
            pytest.fail("second owner acquired workspace")
    assert ws.status()["commit"] == sha
    (ws.root / "notes.md").write_text("local")
    with pytest.raises(ValueError, match="Uncommitted"):
        workspace.resolve_revision(ws.root, None)
    assert workspace.resolve_revision(ws.root, "HEAD") == sha
    changed = commit(ws.root, "development advances")
    assert ws.verify(sha) == sha
    cache = ws.path.parents[1] / "cache"
    cache.mkdir(parents=True)
    with ws.acquire():
        ws.prepare(changed)
    assert cache.is_dir() and (ws.path / "notes.md").read_text() == "local"
    (ws.path / "notes.md").chmod(0o644)
    (ws.path / "notes.md").write_text("must preserve")
    with ws.acquire(), pytest.raises(ValueError, match="Snapshot source changed"):
        ws.prepare(sha)
    assert (ws.path / "notes.md").read_text() == "must preserve"


def test_workspace_refuses_unowned_and_linked_directories(managed):
    ws, sha = managed
    ws.path.parent.mkdir(parents=True)
    ws.path.symlink_to(ws.root)
    with ws.acquire(), pytest.raises(ValueError, match="Linked snapshot"):
        ws.prepare(sha)
    ws.path.unlink()
    ws.path.mkdir()
    with ws.acquire(), pytest.raises(ValueError, match="unmanaged"):
        ws.prepare(sha)
    ws.path.rmdir()
    with ws.acquire():
        ws.prepare(sha)
    (ws.path / "output").symlink_to(ws.root)
    with ws.acquire(), pytest.raises(ValueError, match="Snapshot source changed"):
        ws.prepare(sha)


def test_pinned_preview_uses_committed_inputs(managed, capfd, monkeypatch):
    ws, sha = managed
    store = ws.root / "output/runs"
    config = ws.root / "benchmarks/one.json"
    args = ["campaign", "validate", str(config), "--isolated", "--json"]
    config.write_text("{}")
    monkeypatch.setenv("PYTHONPATH", str(ws.root / "projects/profiler/src"))
    assert ws.execute(args, store, sha) == 0
    result = json.loads(capfd.readouterr().out)
    assert result["stages"] == {"one": 1} and result["isolation"]["commit"] == sha
    assert not store.exists()
    assert ws.execute(["campaign", "validate", "../outside.json", "--isolated"], store, sha) == 1
    assert "committed configuration" in capfd.readouterr().err
    with pytest.raises(ValueError, match="shared run store"):
        ws.execute(args, ws.path / "output/runs", sha)


def test_isolated_campaign_records_pin_and_runs_cpu(managed, capfd, monkeypatch):
    ws, sha = managed
    store = ws.root / "output/runs"
    args = ["campaign", "run", "benchmarks/one.json", "--isolated", "--json"]
    assert ws.execute(args, store) == 0
    state = json.loads(capfd.readouterr().out)
    folder = store / "campaigns" / state["id"]
    assert state["status"] == "completed" and read_campaign(folder)["status"] == "completed"
    assert configuration(folder, state)["isolation"] == state["isolation"]
    assert state["sources"]["workbench"]["branch"] is None
    assert workspace.rev_parse(ws.root, workspace.pin_ref(folder.name)) == sha
    suite = store / "suites" / state["stages"][0]["suite"]
    assert load(suite / "suite.json")["provenance"]["isolation"] == state["isolation"]
    assert state["stages"][0]["counts"] == {"passed": 1}
    assert not (ws.path / "output/runs/suites").exists()
    # Resume a checkpoint after the workspace has been used by a newer revision.
    (ws.root / "next.txt").touch()
    newer = commit(ws.root, "advance")
    with ws.acquire():
        ws.prepare(newer)
    save(folder / "campaign.json", {**state, "status": "paused"})
    saved = {**state["isolation"], "id": folder.name}
    with pytest.raises(ValueError, match="local Git pin"):
        ws.execute([], store, saved={**saved, "commit": newer})
    monkeypatch.setattr(workspace, "Workspace", lambda: ws)
    assert launch(folder, background=False) == 0
    assert ws.inspect() == sha and read_campaign(folder)["status"] == "completed"


def test_background_lease_and_development_edits(managed, capfd):
    ws, sha = managed
    store = ws.root / "output/runs"
    args = ["campaign", "run", "benchmarks/one.json", "--isolated", "--json", "--background"]
    assert ws.execute(args, store) == 0
    state = json.loads(capfd.readouterr().out)
    folder = store / "campaigns" / state["id"]
    assert ws.status()["status"] == "busy"
    with ws.lock.open() as file, pytest.raises(BlockingIOError):
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (ws.root / "models/src/tt_experiments/__init__.py").write_text("raise RuntimeError('changed')")
    commit(ws.root, "change model catalogue during capture")
    with ws.acquire(wait=True):
        assert ws.inspect() == sha
        finished = read_campaign(folder)
        assert finished["status"] == "completed", finished.get("reason")
        assert finished["stages"][0]["counts"] == {"passed": 1}


def test_isolated_full_validation_and_approval(managed, capfd):
    ws, _ = managed
    store = ws.root / "output/runs"
    args = ["benchmark", "validate", "full", "--frontend", "xla", "--isolated", "--json"]
    assert ws.execute(args, store) == 0
    preview = json.loads(capfd.readouterr().out)
    assert preview["captures"] == 16 and preview["isolation"]["commit"] == ws.inspect()
    assert {s["id"] for s in preview["stages"]} == {"xla-inference", "xla-backward"}
    args[1] = "run"
    assert ws.execute([*args, "--patch", "compiler-controls"], store) == 1
    assert "--approve-full" in capfd.readouterr().err
    assert not store.exists()


def test_cli_rejects_ambiguous_execution(capsys):
    assert (
        main(
            ["run", "tiny_mlp", "--purpose", "verification", "--revision", "main", "--allow-dirty"]
        )
        == 1
    )
    assert "Choose --allow-dirty" in capsys.readouterr().err
    assert main(["benchmark", "run", "--isolated", "--allow-dirty"]) == 1
    assert "committed sources" in capsys.readouterr().err


@pytest.mark.parametrize("managed", ["grouped"], indirect=True)
def test_default_grouped_benchmark_routes_to_pinned_cli(managed, tmp_path, monkeypatch, capfd):
    ws, sha = managed
    monkeypatch.setattr(workspace, "WORKSPACE", ws.root)
    monkeypatch.setattr(workspace, "Workspace", lambda: ws)
    cmd = ["--output", str(tmp_path / "output/runs"), "benchmark", "validate", "focus", "--json"]
    assert main(cmd) == 0
    assert json.loads(capfd.readouterr().out)["isolation"]["commit"] == sha
    (ws.root / "dirty").touch()
    assert main(cmd) == 1
    assert "Uncommitted" in capfd.readouterr().err
    assert main([*cmd, "--revision", sha]) == 0
    assert json.loads(capfd.readouterr().out)["isolation"]["commit"] == sha
    assert main([*cmd, "--local"]) == 0
    assert "isolation" not in json.loads(capfd.readouterr().out)


def test_automatic_location_only_for_new_work(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "isolated_default", lambda: True)
    cli = parser()

    def managed(*args):
        return workspace.use_managed(cli.parse_args(args))

    assert managed("benchmark", "run")
    assert managed("campaign", "run", "campaign.json")
    assert managed("run", "tiny_mlp", "--backend", "ttsim")
    assert managed("build", "stack") and managed("smoke") and managed("cache")
    assert not managed("benchmark", "report", "saved")
    assert not managed("campaign", "resume", "saved")
    assert not managed("campaign", "list")
    assert not managed("run", "tiny_mlp")
    assert managed("run", "tiny_mlp", "--backend", "ttsim", "--local")
    assert managed("suite", "--backend", "ttsim", "--allow-dirty")
    path = tmp_path / "suite.json"
    save(path, {"profiles": [{"backend": "ttsim"}]})
    assert managed("suite", "--config", str(path))
    assert not managed("suite", "--config", str(path), "--backend", "cpu")
    monkeypatch.setattr("sys.stdin", StringIO('{"version": 1, "backend": "cpu"}'))
    args = cli.parse_args(["run", "--config", "-"])
    assert not workspace.use_managed(args)
    assert request_from_args(args)["backend"] == "cpu"
    monkeypatch.setattr("sys.stdin", StringIO('{"version": 1, "backend": "ttsim"}'))
    assert managed("run", "--config", "-")
    monkeypatch.setattr(workspace, "isolated_default", lambda: False)
    assert not managed("benchmark", "run")


@pytest.mark.parametrize("managed", ["grouped"], indirect=True)
def test_desktop_event_bridge(managed, tmp_path, monkeypatch):
    from profiler.events import Cancellation, RunStarted, SuiteStarted
    from profiler.interactive import run_managed

    ws, sha = managed
    monkeypatch.setattr(workspace, "Workspace", lambda: ws)
    updates = []
    store = tmp_path / "output/runs"
    request = {"version": 1, "experiment": "tiny_mlp", "steps": 1}
    result = run_managed(request, store, updates.append, Cancellation())
    assert result.code == 0 and any(isinstance(e, RunStarted) for e in updates)
    assert load(result.path / "manifest.json")["provenance"]["isolation"]["commit"] == sha
    result = run_managed(
        {"version": 1, "profiles": [request]}, store, updates.append, Cancellation()
    )
    assert result.code == 0 and any(isinstance(e, SuiteStarted) for e in updates)
    assert load(result.path / "suite.json")["provenance"]["isolation"]["commit"] == sha


def test_tt_lock_shared_between_worktrees(managed, monkeypatch):
    ws, sha = managed
    with ws.acquire():
        ws.prepare(sha)
    monkeypatch.setattr(build, "WORKSPACE", ws.root)
    monkeypatch.setattr(build, "BUILD_RECORD", ws.root / "output/build/profile-stack.json")
    with build.build_lock(True):
        monkeypatch.setattr(build, "WORKSPACE", ws.path)
        monkeypatch.setattr(build, "BUILD_RECORD", ws.path.parents[1] / "build/profile-stack.json")
        with pytest.raises(ValueError, match="Another TT"), build.build_lock(True):
            pytest.fail("second TT job started")


def test_dirty_bytes_are_reproducible_after_working_tree_changes(managed, capfd):
    ws, sha = managed
    store = ws.root / "output/experiments"
    preset = ws.root / "benchmarks/presets/cpu-test.json"
    preset.rename(preset.with_name("new.json"))
    workspace.git(ws.root, "add", "benchmarks/presets")
    config = ws.root / "benchmarks/one.json"
    config.write_text(config.read_text().replace("cpu-test", "new"))
    patch = ws.root / "untracked.patch"
    patch.write_bytes(b"\x00\x01 \r\n")
    patch.chmod(0o755)
    (ws.root / "link").symlink_to("untracked.patch")
    before = workspace.git(ws.root, "status", "--porcelain")
    args = ["campaign", "validate", "benchmarks/one.json", "--json"]
    assert ws.execute(args, store, dirty=True) == 0
    info = json.loads(capfd.readouterr().out)["isolation"]
    assert info["dirty"] and info["commit"] == sha
    assert workspace.git(ws.root, "status", "--porcelain") == before
    assert ws.store.freeze(ws.root, sha, dirty=True)["snapshot_id"] == info["snapshot_id"]
    patch.unlink()
    config.write_text("{}")
    with ws.acquire():
        ws.prepare(sha)
    assert ws.execute(args, store, snapshot=info["snapshot_id"]) == 0
    assert json.loads(capfd.readouterr().out)["isolation"] == info
    assert (ws.path / "link").read_bytes() == b"\x00\x01 \r\n"
    assert (ws.path / "untracked.patch").stat().st_mode & 0o777 == 0o555
    assert not (ws.path / preset.relative_to(ws.root)).exists()
    assert ws.store.describe(info["snapshot_id"])["protected"]


def test_dirty_campaign_pins_archive_and_restores_for_resume(managed, capfd, monkeypatch):
    ws, _ = managed
    (ws.root / "scratch").write_text("private state")
    store = ws.root / "output/experiments"
    assert ws.execute(["campaign", "run", "benchmarks/one.json", "--json"], store, dirty=True) == 0
    state = json.loads(capfd.readouterr().out)
    assert state["status"] == "completed" and state["sources"]["workbench"]["dirty"]
    folder = store / "campaigns" / state["id"]
    key = state["isolation"]["snapshot_id"]
    assert str(folder) in ws.store.describe(key)["references"]
    (ws.root / "scratch").unlink()
    save(folder / "campaign.json", {**state, "status": "paused"})
    monkeypatch.setattr(workspace, "Workspace", lambda: ws)
    assert launch(folder, background=False) == 0
    assert (ws.path / "scratch").read_text() == "private state"
    assert read_campaign(folder)["status"] == "completed"


def test_snapshot_corruption_unsafe_links_and_cleanup(managed, tmp_path):
    ws, sha = managed
    with ws.store.lease():
        key = ws.store.freeze(ws.root, sha)["snapshot_id"]
        with pytest.raises(ValueError, match="in use"), ws.store.lease(cleanup=True):
            pytest.fail("pruned an active snapshot")
    entry = ws.store.describe(key)
    assert not entry["protected"]
    with ws.store.lease(cleanup=True):
        ws.store.prune(entry)
    assert not ws.store.entries()
    link = ws.root / "escape"
    link.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Unsafe snapshot link"):
        ws.store.freeze(ws.root, sha, dirty=True)
    link.unlink()
    assert not ws.store.entries()
    assert ws.store.freeze(ws.root, sha)["snapshot_id"] == key
    ws.store.reference(key, tmp_path / "saved")
    with pytest.raises(ValueError, match="protected"):
        ws.store.prune(entry)
    (ws.store.root / key / "source.zip").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="archive changed"):
        ws.execute([], tmp_path / "runs", snapshot=key)
    assert not ws.path.exists()


def test_freeze_before_queue_and_detect_concurrent_edits(managed, monkeypatch):
    from profiler import snapshots

    ws, sha = managed
    notes = ws.root / "notes.md"
    notes.write_text("before")
    original = ws.acquire

    def wait(**kwargs):
        notes.write_text("after")
        return original(**kwargs)

    monkeypatch.setattr(ws, "acquire", wait)
    assert (
        ws.execute(
            ["benchmark", "validate", "focus"],
            ws.root / "output/experiments",
            experimental=True,
            dirty=True,
        )
        == 0
    )
    assert (ws.path / "notes.md").read_text() == "before"
    assert notes.read_text() == "after"
    working = snapshots._working

    def edit(root):
        yield from working(root)
        notes.write_text("changed during freeze")

    monkeypatch.setattr(snapshots, "_working", edit)
    with pytest.raises(ValueError, match="changed while freezing"):
        ws.store.freeze(ws.root, sha, dirty=True)
