"""Verify optional patch sets with real Git trees and a fake TT compiler."""

import json
import subprocess

import pytest

from profiler import build, jobs, patches, provenance, runner, scheduler
from profiler.api import Cancellation, SuiteRerun, resolve_job, run_profile
from profiler.capture import manifest
from profiler.cli import main, parser, request_from_args
from tt_trace.artifacts import load, new_run, save, saved_profile, suite_profile


def diff(before, after):
    return f"--- a/value\n+++ b/value\n@@ -1 +1 @@\n-{before}\n+{after}\n"


def put(root, name, repo, before, after):
    path = root / name / repo / "01-change.patch"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(diff(before, after))
    return path


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "library"
    monkeypatch.setattr(patches, "PATCHES", root)
    put(root, "first", "tt-metal", "base", "one")
    put(root, "second", "tt-metal", "one", "two")
    put(root, "second", "tt-mlir", "base", "changed")
    return root


def args(*flags):
    return request_from_args(parser().parse_args(["suite", *flags]))


def request(*names):
    row = {"version": 1, "experiment": "tiny_mlp", "backend": "ttsim"}
    return {
        "version": 1,
        "profiles": [
            {**row, "variant": mode, "math_fidelity": mode} for mode in ("hifi3", "hifi4")
        ],
        "performance_patches": list(names),
        "workers": 2,
    }


def test_patch_options_are_suite_only(library, tmp_path):
    config = args(
        "--models", "resnet18", "--backend", "ttsim", "--patch", "first", "--patch", "second"
    )
    assert resolve_job(config).suite["performance_patches"] == ["first", "second"]
    assert "performance_patches" not in config["profiles"][0]
    file = tmp_path / "preset.json"
    save(file, config)
    assert "performance_patches" not in args("--config", str(file), "--no-patches")
    assert args("--config", str(file), "--patch", "first")["performance_patches"] == ["first"]
    for option in ("--retry", "--rerun"):
        with pytest.raises(ValueError, match="reuse saved patches"):
            args(option, "suite", "--patch", "first")
    for names in ([".."], ["a/b"], [False], ["first", "first"], "first", None):
        with pytest.raises(ValueError, match="patch"):
            resolve_job({**config, "performance_patches": names})
    with pytest.raises(ValueError, match="TT-Sim"):
        resolve_job({**config, "profiles": [{"version": 1, "experiment": "tiny_mlp"}]})
    with pytest.raises(ValueError, match="Unknown preset"):
        resolve_job({"version": 1, "experiment": "tiny_mlp", "performance_patches": ["first"]})
    with pytest.raises(ValueError, match="Missing"):
        patches.read_series(request("missing"), tmp_path)
    (library / "link").symlink_to(library / "first")
    with pytest.raises(ValueError, match="Linked"):
        patches.read_series(request("link"), tmp_path)
    put(library, "invalid", "unsupported", "base", "bad")
    with pytest.raises(ValueError, match="Unsupported patch target"):
        patches.read_series(request("invalid"), tmp_path)


@pytest.mark.parametrize("section", patches.SECTIONS.values())
def test_retired_ids_block_local_selection_and_import(
    library, tmp_path, section, capsys, monkeypatch
):
    # Exercise alias retirement independently of the current promotion list.
    monkeypatch.setattr(patches, "PROMOTED", frozenset())
    retired = library.with_name("archive") / section
    put(retired, "residual-guard", "tt-metal", "base", "retired")
    # Even if a directory is copied back by hand, its archived name stays reserved.
    source = put(library, "p2-residual-guard", "tt-metal", "base", "local")
    assert main(["patches", "--json"]) == 0
    assert "residual-guard" not in capsys.readouterr().out
    for name in ("residual-guard", "p2-residual-guard"):
        with pytest.raises(ValueError, match="Retired patch set"):
            patches.local_set(name)
        with pytest.raises(ValueError, match="Retired patch set"):
            resolve_job(request(name))
        with pytest.raises(ValueError, match="Retired patch set"):
            patches.read_series(request(name), tmp_path)
        for kind in patches.SECTIONS:
            with pytest.raises(ValueError, match="Retired patch set"):
                patches.import_patch(name, "tt-metal", source, kind=kind)


def test_retiring_set_keeps_pinned_rerun(stack, library, tmp_path):
    _, captures, _ = stack
    original = run_profile(request("first", "second"), output=tmp_path)
    assert original.code == 0
    before = load(original.path / "suite.json")["provenance"]
    archived = library.with_name("archive") / "performance"
    archived.mkdir(parents=True)
    (library / "second").rename(archived / "second")
    put(archived, "second", "tt-metal", "one", "unrelated")
    assert patches.available() == ["first"]
    with pytest.raises(ValueError, match="Retired patch set"):
        resolve_job(args("--models", "tiny_mlp", "--backend", "ttsim", "--patch", "second"))
    result = run_profile(SuiteRerun(original.path.name, ("tiny_mlp--hifi3",)), output=tmp_path)
    assert result.code == 0
    assert captures[-1]["build_id"] == before["build_id"]
    assert captures[-1]["performance_patches"] == before["performance_patches"]


def test_candidate_discovery_order_and_aliases(library, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(patches, "PROMOTED", frozenset())
    candidates = library.with_name("candidates")
    put(candidates, "residual-guard", "tt-metal", "one", "two")
    assert main(["patches", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["candidate_patches"] == ["residual-guard"]
    assert listing["performance_patches"] == ["first", "second"]
    base = ("--models", "tiny_mlp", "--backend", "ttsim")
    selected = args(*base, "--patch", "first", "--candidate", "residual-guard", "--patch", "second")
    ids = ["first", "p2-residual-guard", "second"]
    assert resolve_job(selected).suite["performance_patches"] == ids
    assert patches.read_series(selected, tmp_path) == patches.read_series(request(*ids), tmp_path)
    preset = tmp_path / "preset.json"
    with pytest.raises(ValueError, match="only one"):
        resolve_job({**request(), "patches": ids})
    save(preset, {"version": 1, "profiles": request()["profiles"], "patches": ids})
    assert resolve_job(load(preset)).suite["performance_patches"] == ids
    assert not resolve_job(args("--config", str(preset), "--no-patches")).suite.get(
        "performance_patches"
    )
    with pytest.raises(ValueError, match="only once"):
        resolve_job(request("residual-guard", "p2-residual-guard"))
    with pytest.raises(ValueError, match="no-patches"):
        args(*base, "--no-patches", "--candidate", "residual-guard")
    with pytest.raises(SystemExit):
        args(*base, "--candidate", "first")
    with pytest.raises(ValueError, match="already exists"):
        patches.import_patch("first", "tt-metal", preset, kind="candidate")
    put(library, "p2-residual-guard", "tt-metal", "one", "two")
    with pytest.raises(ValueError, match="Ambiguous"):
        patches.read_series(request("residual-guard"), tmp_path)


def test_precision_selection_and_mixed_order(library, tmp_path, capsys):
    put(library.with_name("precision"), "precise", "tt-metal", "one", "two")
    put(library.with_name("candidates"), "guard", "tt-mlir", "base", "fixed")
    assert main(["patches"]) == 0
    assert "Precision patches: precise" in capsys.readouterr().out
    for command in (["patches", "--json"], ["options"]):
        assert main(command) == 0
        listing = json.loads(capsys.readouterr().out)
        assert listing["precision_patches"] == ["precise"]
        assert listing["candidate_patches"] == ["guard"]
        assert listing["performance_patches"] == ["first", "second"]

    base = ("--models", "tiny_mlp", "--backend", "ttsim", "--precision", "bfloat16")
    selected = args(
        *base, "--candidate", "guard", "--patch", "first", "--precision-patch", "precise"
    )
    job = resolve_job(selected)
    assert job.profiles[0].precision == "bfloat16"
    assert job.suite["performance_patches"] == ["guard", "first", "precise"]
    assert resolve_job(args(*base, "--patch", "precise")) == resolve_job(
        args(*base, "--precision-patch", "precise")
    )
    config = tmp_path / "preset.json"
    save(config, selected)
    assert "performance_patches" not in args("--config", str(config), "--no-patches")
    assert args("--config", str(config), "--precision-patch", "precise")["performance_patches"] == [
        "precise"
    ]
    with pytest.raises(ValueError, match="only once"):
        resolve_job(args(*base, "--precision-patch", "precise", "--patch", "precise"))
    with pytest.raises(ValueError, match="no-patches"):
        args(*base, "--no-patches", "--precision-patch", "precise")
    for name in ("guard", "first", "missing"):
        with pytest.raises(SystemExit):
            args(*base, "--precision-patch", name)
    with pytest.raises(SystemExit):
        args(*base, "--candidate", "precise")
    assert "--precision-patch precise" in capsys.readouterr().err
    with pytest.raises(ValueError, match="already exists"):
        patches.import_patch("precise", "tt-metal", config, kind="candidate")
    put(library, "precise", "tt-metal", "one", "bad")
    with pytest.raises(ValueError, match="Ambiguous"):
        patches.read_series(selected, tmp_path)


@pytest.mark.parametrize("kind,section", [("candidate", "candidates"), ("precision", "precision")])
def test_relocation_keeps_build_and_archive_identity(stack, library, tmp_path, kind, section):
    stages, _, _ = stack
    old = run_profile(request("first", "second"), output=tmp_path)
    assert old.code == 0
    state = load(old.path / "suite.json")
    before = state["provenance"]
    # Pre-migration archives only had the ordered manifest in performance/.
    before.pop("patch_categories")
    save(old.path / "suite.json", state)
    destination = library.with_name(section)
    destination.mkdir()
    (library / "second").rename(destination / "second")
    new = run_profile(request("first", "second"), output=tmp_path)
    assert new.code == 0
    after = load(new.path / "suite.json")["provenance"]
    assert after["patch_categories"] == {"first": "performance", "second": kind}
    for key in ("performance_patches", "performance_stack", "build_id"):
        assert before[key] == after[key]
    assert stages == ["refresh", "check", "check"]
    old_config = load(old.path / "configuration.json")
    new_config = load(new.path / "configuration.json")
    put(destination, "second", "tt-metal", "one", "changed")
    assert patches.read_series(old_config, tmp_path) == patches.read_series(new_config, tmp_path)
    assert (new.path / "patches/performance/first").is_dir()
    assert not (new.path / "patches/performance/second").exists()
    candidate = new.path / "patches" / section / "second/tt-metal/01-change.patch"
    candidate.write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        patches.read_series(new_config, tmp_path)
    assert patches.read_series(old_config, tmp_path)[0] == before["performance_patches"]


def test_split_preserves_pinned_candidate_and_uses_independent_local_sets(
    stack, library, tmp_path, monkeypatch
):
    # Recreate the split before the cast guard became standard.
    monkeypatch.setattr(patches, "PROMOTED", frozenset())
    stages, captures, _ = stack
    candidates = library.with_name("candidates")
    precision = library.with_name("precision")
    put(candidates, "training-forward", "tt-mlir", "base", "guard")
    put(candidates, "training-forward", "tt-xla", "base", "precise")
    original = run_profile(request("training-forward"), output=tmp_path)
    assert original.code == 0
    before = load(original.path / "suite.json")["provenance"]
    assert before["patch_categories"] == {"training-forward": "candidate"}
    pinned = suite_profile(original.path)
    precision.mkdir()
    (candidates / "bf16-roundtrip").mkdir()
    (candidates / "training-forward/tt-mlir").rename(candidates / "bf16-roundtrip/tt-mlir")
    (candidates / "training-forward").rename(precision / "training-forward")
    for name, repo in (("training-forward", "tt-xla"), ("bf16-roundtrip", "tt-mlir")):
        _, files = patches.read_series(request(name), tmp_path)
        assert list(files) == [f"{name}/{repo}/01-change.patch"]
    result = run_profile(request("bf16-roundtrip", "training-forward", "first"), output=tmp_path)
    assert result.code == 0
    saved = load(result.path / "suite.json")["provenance"]
    assert saved["patch_categories"] == {
        "bf16-roundtrip": "candidate",
        "training-forward": "precision",
        "first": "performance",
    }
    assert (result.path / "patches/precision/training-forward/tt-xla/01-change.patch").is_file()
    assert saved["build_id"] != before["build_id"]
    assert "patch_categories" not in load(result.path / "build.json")["inputs"]
    put(precision, "training-forward", "tt-xla", "base", "edited")
    assert run_profile(pinned, output=tmp_path).code == 0
    for key in ("patch_categories", "performance_patches", "performance_stack", "build_id"):
        assert captures[-1][key] == before[key]
    assert run_profile(suite_profile(result.path), output=tmp_path).code == 0
    assert captures[-1]["build_id"] == saved["build_id"]
    assert stages.count("refresh") == 2


def test_legacy_candidate_snapshot_uses_saved_files_only(library, tmp_path, monkeypatch):
    name = "p2-residual-guard"
    put(library, name, "tt-metal", "base", "fixed")
    folder = tmp_path / "suites/old"
    with monkeypatch.context() as old:
        old.setattr(patches, "PROMOTED", frozenset())
        info = patches.archive(request(name), tmp_path, folder)
    save(folder / "suite.json", {"suite_id": "old", "provenance": {"performance_patches": info}})
    config = {**request(name), "patch_snapshot": {"suite": "old", "sha256": info["sha256"]}}
    (library / name).rename(tmp_path / "removed")
    kinds = {}
    assert patches.read_series(config, tmp_path, kinds=kinds)[0] == info
    assert kinds == {name: "candidate"}
    archive = folder / "patches/performance"
    archive.rename(tmp_path / "outside")
    archive.symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="linked"):
        patches.read_series(config, tmp_path)


@pytest.fixture
def stack(tmp_path, monkeypatch, library):
    # Keep mock stack operations in this interpreter and away from real Podman images.
    monkeypatch.setattr(build.workspace, "isolated_default", lambda: False)
    monkeypatch.setattr(build, "image_id", lambda _: "fake-ci-image")
    from profiler import crank_stack

    monkeypatch.setattr(crank_stack, "BLACKHOLE_SHA256", "sim")
    upstream = tmp_path / "upstream"
    cache = tmp_path / "cache"
    baseline = tmp_path / "build/profile-stack.json"
    baseline.parent.mkdir()
    save(baseline, {"original": True})
    monkeypatch.setattr(build, "ALIGNED_ROOT", tmp_path)
    monkeypatch.setattr(build, "PLUGIN", tmp_path / "plugin")
    monkeypatch.setattr(build, "BACKEND", tmp_path / "backend")
    for module in (build, patches):
        monkeypatch.setattr(module, "UPSTREAM", upstream)
        monkeypatch.setattr(module, "CACHE", cache)
    for module in (build, jobs):
        monkeypatch.setattr(module, "BUILD_RECORD", baseline)
    repos = {"workbench": {"commit": "a" * 40, "dirty": False}}
    repos["sfpi"] = {"commit": "pinned"}
    for name in provenance.STACK:
        path = upstream / name
        path.mkdir(parents=True)
        (path / "value").write_text("base\n")
        if name == "tt-xla":
            (path / "build").mkdir()
            (path / "build/aligned-requirements.lock").write_text("requirements")
            (path / "python_package").mkdir()
            (path / "python_package/requirements.txt").write_text("example\n")
        if name == "tt-metal":
            descriptor = path / "tt_metal/soc_descriptors/blackhole_140_arch.yaml"
            descriptor.parent.mkdir(parents=True)
            descriptor.write_text("test\n")
        subprocess.run(["git", "init", "-q", path], check=True)
        patches.git(path, "add", ".")
        patches.git(
            path,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "base",
        )
        repos[name] = provenance.repository(path)[0]

    monkeypatch.setattr(jobs, "inspect_sources", lambda *a, **kw: (repos, {}))
    monkeypatch.setattr(build, "supported", lambda *_: {"math_fidelity"})
    monkeypatch.setattr(build, "prepare_tracy", lambda *_: None)
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 16)
    stages = []
    captures = []

    def stage(folder, command, *_):
        if command[1:] == ["scripts/bootstrap.py", "--check"]:
            return
        if "--output" in command:
            return
        assert command[2] == "--performance-stack"
        root = command[3]
        stages.append(command[4])
        if command[4] == "refresh":
            (root / "plugin").write_bytes((root / "upstream/tt-metal/value").read_bytes())

    def artifacts(root):
        return {
            "libttsim.so": "sim",
            "soc_descriptor.yaml": provenance.digest(
                root / "upstream/tt-metal/tt_metal/soc_descriptors/blackhole_140_arch.yaml"
            ),
            "pjrt_plugin_tt.so": provenance.digest(root / "plugin"),
        }

    def capture(profile, notify, cancelled, *, run, provenance, tracy):
        captures.append(provenance)
        result = manifest(run, profile, provenance)
        result.update(status="completed", numeric_pass=True)
        save(run / "manifest.json", result)
        return 0

    monkeypatch.setattr(build, "artifacts", artifacts)
    monkeypatch.setattr(build, "run_stage", stage)
    monkeypatch.setattr(scheduler, "capture", capture)
    return stages, captures, repos


def test_one_patched_build_and_pinned_reruns(stack, tmp_path, library):
    stages, captures, _ = stack
    result = run_profile(request("first", "second"), output=tmp_path)
    assert result.code == 0, load(result.path / "suite.json").get("error")
    assert stages == ["refresh", "check"]
    folder = result.path
    configuration = load(folder / "configuration.json")
    state = load(folder / "suite.json")
    shared = state["provenance"]
    info = shared["performance_patches"]
    assert info["sets"] == ["first", "second"]
    assert len(info["files"]) == 3
    assert configuration["patch_snapshot"]["sha256"] == info["sha256"]
    assert len(captures) == 2
    assert all(
        p["performance_patches"] == info and p["build_id"] == shared["build_id"] for p in captures
    )
    assert load(folder / "build.json")["inputs"]["performance_patches"] == info
    assert load(jobs.BUILD_RECORD) == {"original": True}
    root = build.stack_root(shared)
    assert (root / "upstream/tt-metal/value").read_text() == "two\n"
    assert (root / "upstream/tt-mlir/value").read_text() == "changed\n"
    for repo in provenance.STACK:
        assert (patches.UPSTREAM / repo / "value").read_text() == "base\n"
        assert not provenance.repository(patches.UPSTREAM / repo)[0]["dirty"]
    key = "tiny_mlp--hifi3"
    single = saved_profile(load(folder / "models" / key / "manifest.json"))
    assert single["patch_snapshot"] == configuration["patch_snapshot"]

    # The library changes, but reruns and retries must still apply the archived bytes.
    put(library, "second", "tt-metal", "one", "different")
    rerun = SuiteRerun(folder.name, (key,))
    assert run_profile(rerun, output=tmp_path).code == 0
    assert captures[-1]["build_id"] == shared["build_id"]
    assert stages == ["refresh", "check", "check"]
    current = load(folder / "suite.json")
    current["models"][key]["status"] = "mismatch"
    save(folder / "suite.json", current)
    retry = run_profile(suite_profile(folder, retry=True), output=tmp_path)
    assert retry.code == 0
    assert load(retry.path / "configuration.json")["patch_snapshot"]["suite"] == retry.path.name
    assert captures[-1]["performance_patches"] == info
    assert run_profile(request("first", "second"), output=tmp_path).code == 0
    assert stages.count("refresh") == 2
    assert captures[-1]["build_id"] != shared["build_id"]
    assert build.stack_root(captures[-1]) != root
    assert len(captures) == 6

    (folder / "patches/performance" / info["files"][0]["path"]).write_text("modified")
    with pytest.raises(ValueError, match="Saved patches have changed"):
        run_profile(rerun, output=tmp_path)
    assert load(folder / "suite.json") == current and len(captures) == 6


def test_patch_failure_or_cancellation_starts_no_workers(stack, tmp_path):
    stages, captures, repos = stack
    result = run_profile(request("second", "first"), output=tmp_path)
    assert result.code == 1
    suite = load(result.path / "suite.json")
    assert "Cannot apply" in suite["error"] and "01-change.patch" in suite["error"]
    assert {row["status"] for row in suite["models"].values()} == {"skipped"}
    token = Cancellation()
    token.cancel()
    assert run_profile(request("first"), output=tmp_path, cancelled=token).code == 130
    repos["tt-metal"]["dirty"] = True
    with pytest.raises(provenance.DirtySources, match="upstream sources: tt-metal"):
        run_profile(request("first"), output=tmp_path, allow_dirty=True)
    assert not captures and not stages
    assert not patches.CACHE.exists()
    assert (patches.UPSTREAM / "tt-metal/value").read_text() == "base\n"


def test_edited_cache_rejected(stack, tmp_path):
    stages, captures, _ = stack
    assert run_profile(request("first"), output=tmp_path).code == 0
    root = build.stack_root(captures[0])
    (root / "upstream/tt-metal/value").write_text("unexpected\n")
    result = run_profile(request("first"), output=tmp_path)
    assert result.code == 1
    assert "Patched build sources changed" in load(result.path / "suite.json")["error"]
    assert len(captures) == 2 and stages == ["refresh", "check"]


def test_promoted_fix_rejects_duplicate_archived_patch(stack, tmp_path, library):
    stages, captures, repos = stack
    config = request("first")
    saved = tmp_path / "suites" / "previous"
    info, files = patches.read_series(config, tmp_path)
    assert patches.archive(config, tmp_path, saved) == info
    save(
        saved / "suite.json", {"suite_id": saved.name, "provenance": {"performance_patches": info}}
    )
    config["patch_snapshot"] = {"suite": saved.name, "sha256": info["sha256"]}
    repo = patches.UPSTREAM / "tt-metal"
    (repo / "value").write_text("one\n")
    patches.git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "-qam",
        "standard fix",
    )
    repos["tt-metal"] = provenance.repository(repo)[0]
    assert patches.read_series(config, tmp_path) == (info, files)
    result = run_profile(config, output=tmp_path)
    assert result.code == 1
    assert "already present" in load(result.path / "suite.json")["error"]
    assert not captures and not stages
    assert (repo / "value").read_text() == "one\n"
    assert patches.read_series(config, tmp_path) == (info, files)


def test_worker_uses_patched_build(stack, tmp_path, monkeypatch):
    _, captures, _ = stack
    config = request("first")
    assert run_profile(config, output=tmp_path).code == 0
    profile = resolve_job(config).profiles[0]
    info = captures[0]
    root = build.stack_root(info)
    simulator = root / "toolchains/ttsim/blackhole"
    simulator.mkdir()
    (simulator / "soc_descriptor.yaml").write_text("patched")
    run = new_run(tmp_path, profile.experiment, "ttsim")
    cfg = manifest(run, profile, info)
    tools = build.TracyTools(None, None, None, "test")
    runner.prepare(run, cfg, tools)
    assert (run / "inputs/soc_descriptor.yaml").read_text() == "patched"

    def launch(command, **kwargs):
        assert command == ["bash", build.STACK_SCRIPT, "--performance-stack", root, "worker", run]
        raise RuntimeError("worker launched")

    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    with pytest.raises(RuntimeError, match="worker launched"):
        runner.run_worker(run, cfg, None, None)
