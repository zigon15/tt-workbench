"""Suite orchestration, build invalidation and source identity without a TT device."""

import json
import subprocess
import threading

import pytest
import torch

from profiler import provenance, suite
from profiler.cli import main
from profiler.config import resolve
from profiler.runner import fixture_and_reference
from tt_experiments import BENCHMARKS
from tt_trace.artifacts import load, resolve_run, save


def test_git_state(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-C", tmp_path, *args], check=True)

    git("init", "-q")
    git("config", "user.email", "local@example.org")
    git("config", "user.name", "Local")
    (tmp_path / "tracked").write_text("a\n")
    (tmp_path / ".gitignore").write_text("generated\n")
    git("add", ".")
    git("commit", "-qm", "initial")
    (tmp_path / "generated").write_text("ignored")
    info, patch = provenance.repository(tmp_path)
    assert len(info["commit"]) == 40 and info["subject"] == "initial"
    assert not info["dirty"] and not patch
    git("checkout", "--detach", "-q")
    (tmp_path / "tracked").write_text("b\n")
    git("add", "tracked")
    info, patch = provenance.repository(tmp_path)
    assert info["branch"] is None and info["dirty"] and b"+b" in patch
    (tmp_path / "tracked").write_text("c\n")
    (tmp_path / "new file").write_text("untracked\n")
    other, patch = provenance.repository(tmp_path)
    assert b"+c" in patch and other["index_sha256"] == info["index_sha256"]
    assert other["patch_sha256"] != info["patch_sha256"]
    assert list(other["untracked"]) == ["new file"]
    monkeypatch.setattr(provenance, "WORKSPACE", tmp_path)
    target = tmp_path / "captures"
    assert main(["run", "--output", str(target)]) == 1
    assert not target.exists()
    provenance.require_clean({"workbench": other}, True)


def test_build_cache(monkeypatch, tmp_path):
    for name in ("TT_METAL_RUNTIME_ROOT", "TT_METAL_SIMULATOR", "TT_PJRT_PLUGIN_DIR"):
        monkeypatch.delenv(name, raising=False)
    inputs = {
        "sources": {name: {"commit": "old"} for name in provenance.STACK},
        "sim_script": "sim",
        "requirements": "req",
    }
    files = {"soc_descriptor.yaml": "soc", "libttsim.so": "sim", "libtt_metal.so": "lib"}
    cached = {"inputs": inputs, "artifacts": files}
    monkeypatch.setattr(provenance, "previous_build", lambda: cached)
    monkeypatch.setattr(provenance, "build_inputs", lambda repos: repos)
    monkeypatch.setattr(provenance, "artifacts", lambda: files.copy())
    monkeypatch.setattr(provenance, "digest", lambda _: "soc")
    calls = []
    monkeypatch.setattr(provenance, "run_stage", lambda _, command, *args: calls.append(command))

    def build(key):
        provenance.ensure_stack(tmp_path, key, None, None, None)

    build(inputs)
    assert not calls
    for key in ("commit", "patch_sha256", "index_sha256", "untracked"):
        changed = json.loads(json.dumps(inputs))
        changed["sources"]["tt-metal"][key] = "different"
        build(changed)
        assert calls.pop()[-1] == "refresh"
    cached["artifacts"] = {**files, "libtt_metal.so": "tampered"}
    build(inputs)
    assert calls.pop()[-1] == "refresh"
    assert not calls


def test_wheel_requires_matching_sources_and_artifact(tmp_path, monkeypatch):
    inputs = {"sources": {k: {"commit": k, "dirty": False} for k in provenance.STACK}}
    plugin = tmp_path / "pjrt_plugin_tt.so"
    plugin.write_bytes(b"known")
    (tmp_path / "libttsim.so").write_bytes(b"sim")
    monkeypatch.setattr(provenance, "SIMULATOR", tmp_path)
    summary = "commit=tt-xla, tt-mlir-commit=tt-mlir, tt-metal-commit=tt-metal"
    monkeypatch.setattr(
        subprocess, "check_output", lambda *a, **k: json.dumps([summary, str(tmp_path)])
    )
    assert provenance.wheel_info(plugin, inputs) is None
    save(
        tmp_path / "profile-build.json",
        {"inputs": inputs, "plugin_sha256": provenance.digest(plugin)},
    )
    assert provenance.wheel_info(plugin, inputs)["runtime"] == "wheel"
    inputs["sources"]["tt-metal"]["dirty"] = True
    assert provenance.wheel_info(plugin, inputs) is None
    inputs["sources"]["tt-metal"]["dirty"] = False
    plugin.write_bytes(b"changed")
    assert provenance.wheel_info(plugin, inputs) is None


def test_source_change_invalidates_capture(tmp_path, monkeypatch):
    def fake(output, profile, notify, cancelled, *, run, provenance):
        save(run / "manifest.json", {"status": "completed", "numeric_pass": True})
        return 0

    states = iter(("first", "second"))
    monkeypatch.setattr(suite, "capture", fake)
    monkeypatch.setattr(
        suite,
        "inspect_sources",
        lambda *a, **kw: ({"workbench": {"commit": next(states), "dirty": False}}, {}),
    )
    assert main(["run", "--output", str(tmp_path)]) == 1
    manifest = next(tmp_path.glob("single/*/manifest.json"))
    assert load(manifest)["source_changed"]


def test_suite_validation(tmp_path):
    data = {"version": 1, "profiles": [{"version": 1, "experiment": "tiny_mlp"}]}
    for change in (
        {"workers": 0},
        {"workers": True},
        {"allow_dirty": True},
        {"profiles": []},
        {"profiles": data["profiles"] * 2},
        {"profiles": [{"version": 1, "experiment": "tiny_mlp", "size": 8}]},
    ):
        with pytest.raises(ValueError):
            suite.resolve_suite_config(tmp_path, {**data, **change})
    assert (
        main(
            [
                "suite",
                "--models",
                "tiny_cnn",
                "resnet18",
                "--size",
                "8",
                "--allow-dirty",
                "--output",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert list(tmp_path.iterdir()) == []


def test_concurrent_failures_and_retry(tmp_path, monkeypatch):
    ready = threading.Barrier(2)
    slots = set()

    def fake(output, profile, notify, cancelled, *, run, provenance):
        slots.add(provenance["slot"])
        if not retrying:
            ready.wait(5)
        assert not cancelled()
        code = 0 if retrying or profile.experiment == "tiny_cnn" else 2
        save(run / "manifest.json", {"numeric_pass": code == 0, "provenance": provenance})
        return code

    retrying = False
    monkeypatch.setattr(suite, "capture", fake)
    monkeypatch.setattr(suite, "memory_budget", lambda: 32)
    args = ["suite", "--output", str(tmp_path), "--workers", "2", "--allow-dirty"]
    assert main([*args, "--models", "tiny_cnn", "tiny_mlp"]) == 2
    path = next((tmp_path / "suites").iterdir())
    assert slots == {0, 1}
    state = load(path / "suite.json")
    assert state["status"] == "mismatch"
    assert state["models"]["tiny_mlp"]["status"] == "mismatch"
    assert resolve_run(tmp_path, state["models"]["tiny_mlp"]["run_id"]) == path / "models/tiny_mlp"
    assert "allow_dirty" not in load(path / "configuration.json")
    retrying = True
    assert main([*args, "--retry", path.name]) == 0
    retry = next(p for p in (tmp_path / "suites").iterdir() if p != path)
    assert load(retry / "suite.json")["retry_of"] == path.name
    assert list(load(retry / "results.json")) == ["tiny_mlp"]
    assert load(path / "suite.json") == state


def test_stop_and_cancel(tmp_path, monkeypatch):
    def fake(output, profile, notify, cancelled, *, run, provenance):
        save(run / "manifest.json", {"status": "failed"})
        return 1

    monkeypatch.setattr(suite, "capture", fake)
    profiles = [resolve(tmp_path, {"experiment": name}) for name in ("tiny_mlp", "tiny_cnn")]
    for cancelled, code, expected in ((False, 1, "skipped"), (True, 130, "cancelled")):
        output = tmp_path / str(code)
        assert (
            suite.run_job(
                output,
                profiles,
                lambda *a, **k: None,
                lambda name=None, flag=cancelled: flag,
                allow_dirty=True,
                suite={"workers": 1, "fail_fast": True},
            )
            == code
        )
        path = next((output / "suites").iterdir())
        assert load(path / "results.json")["tiny_cnn"]["status"] == expected


@pytest.mark.parametrize("model", BENCHMARKS)
def test_fixtures(model):
    size = BENCHMARKS[model].sizes[0]
    training = model != "alexnet"
    fixture, expected = fixture_and_reference(model, 5, size, forward_only=not training)
    if model == "tiny_mlp":
        assert fixture["x"].shape == (1, size)
    if model in ("encoder_decoder_cnn", "tiny_mlp", "residual_cnn"):
        assert expected["y"].shape == fixture["x"].shape
    if training:
        assert expected["x.grad"].shape == fixture["x"].shape
    assert torch.isfinite(expected["y"]).all()
