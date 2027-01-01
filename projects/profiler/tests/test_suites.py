"""Suite orchestration, build invalidation and source identity without a TT device."""

import json
import subprocess
import threading

import pytest
import torch

from profiler import build, config, jobs, provenance, runner, scheduler
from profiler.capture import manifest
from profiler.cli import main
from profiler.config import resolve
from profiler.fixtures import fixture_and_reference
from tt_experiments import MODELS, benchmark_names
from tt_trace.artifacts import load, new_run, resolve_run, save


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
    assert main(["run", "--purpose", "diagnostic", "--output", str(target)]) == 1
    assert not target.exists()
    provenance.require_clean({"workbench": other}, True)


def test_build_cache(monkeypatch, tmp_path):
    for name in ("TT_METAL_RUNTIME_ROOT", "TT_METAL_SIMULATOR", "TT_PJRT_PLUGIN_DIR"):
        monkeypatch.delenv(name, raising=False)
    from profiler import crank_stack

    monkeypatch.setattr(crank_stack, "BLACKHOLE_SHA256", "sim")
    monkeypatch.setattr(build, "ALIGNED_ROOT", tmp_path / "stack")
    req = build.ALIGNED_ROOT / "upstream/tt-xla/build/aligned-requirements.lock"
    req.parent.mkdir(parents=True)
    req.touch()
    inputs = {
        "image": "known-ci-image",
        "sources": {name: {"commit": "old"} for name in provenance.STACK},
        "sim_script": "sim",
        "requirements": "req",
    }
    files = {"soc_descriptor.yaml": "soc", "libttsim.so": "sim", "libtt_metal.so": "lib"}
    cached = {"inputs": inputs, "artifacts": files}
    monkeypatch.setattr(build, "previous_build", lambda: cached)
    monkeypatch.setattr(build, "build_inputs", lambda repos: repos.copy())
    monkeypatch.setattr(build, "artifacts", lambda: files.copy())
    monkeypatch.setattr(build, "digest", lambda _: "soc")
    calls = []
    monkeypatch.setattr(build, "run_stage", lambda _, command, *args: calls.append(command))

    def check(key):
        build.ensure_stack(tmp_path, key, None, None)
        assert calls.pop(0)[1:] == ["scripts/bootstrap.py", "--check"]

    check(inputs)
    assert not calls
    check({**inputs, "image": "new-ci-image"})
    assert calls.pop()[-1] == "refresh"
    for key in ("commit", "patch_sha256", "index_sha256", "untracked"):
        changed = json.loads(json.dumps(inputs))
        changed["sources"]["tt-metal"][key] = "different"
        check(changed)
        assert calls.pop()[-1] == "refresh"
    cached["artifacts"] = {**files, "libtt_metal.so": "tampered"}
    check(inputs)
    assert calls.pop()[-1] == "refresh"
    assert not calls


def test_options_never_probe_runtime(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("options must be static")

    monkeypatch.setattr(provenance, "inspect_sources", unexpected)
    monkeypatch.setattr(build, "artifacts", unexpected)
    monkeypatch.setattr(build, "supported", unexpected)
    assert main(["options"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert "source" not in schema and "tt_python" not in schema
    assert "supported" not in schema["optimizations"]["fx_fusion"]
    with pytest.raises(ValueError, match="Remove tt_python"):
        config.preset({"version": 1, "tt_python": "/custom/python"})


def test_suite_reuses_verified_tools_and_simulator(tmp_path, monkeypatch):
    artifacts = {"libttsim.so": "sim", "pjrt_plugin_tt.so": "plugin"}
    record = {"runtime": "source", "inputs": {"image": "known-ci-image"}, "artifacts": artifacts}
    monkeypatch.setattr(build, "ensure_stack", lambda *a: record)
    monkeypatch.setattr(build, "run_stage", lambda *a: None)
    monkeypatch.setattr(runner, "SIMULATOR", tmp_path)
    (tmp_path / "soc_descriptor.yaml").write_text("arch: blackhole")
    monkeypatch.setattr(build, "ALIGNED_ROOT", tmp_path)
    monkeypatch.setattr(build, "PLUGIN", tmp_path / "plugin")
    monkeypatch.setattr(build, "BACKEND", tmp_path / "backend")
    directory = tmp_path / "toolchains/tracy"
    directory.mkdir(parents=True)
    for name in ("capture", "csvexport", "memory"):
        (directory / f"tracy-{name}").touch()
    record["environment_sha256"] = "test"
    version = "tracy-capture 0.14.1 test"
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, version + "\n")
    )
    profiles = [
        resolve(tmp_path, {"experiment": name, "backend": "ttsim"})
        for name in ("tiny_cnn", "tiny_mlp")
    ]
    info, tools = build.prepare_stack(tmp_path, profiles, {}, None, None)
    assert info["image"] == "known-ci-image"
    for profile in profiles:
        run = new_run(tmp_path, profile.experiment, "ttsim")
        runner.prepare(run, manifest(run, profile, info), tools)
        cfg = load(run / "manifest.json")
        assert cfg["simulator_sha256"] == "sim"
        assert cfg["tracy_capture"] == version
    assert tools.memory == directory / "tracy-memory"
    version = "tracy-capture 0.12.0 test"
    with pytest.raises(ValueError, match="Unsupported Tracy version"):
        build.prepare_tracy(tmp_path, None, None)


def test_source_change_invalidates_capture(tmp_path, monkeypatch):
    def fake(profile, notify, cancelled, *, run, provenance, tracy):
        save(run / "manifest.json", {"status": "completed", "numeric_pass": True})
        return 0

    states = iter(("first", "second"))
    monkeypatch.setattr(jobs, "capture", fake)
    monkeypatch.setattr(scheduler, "capture", fake)
    monkeypatch.setattr(
        jobs,
        "inspect_sources",
        lambda *a, **kw: ({"workbench": {"commit": next(states), "dirty": False}}, {}),
    )
    assert main(["run", "--purpose", "diagnostic", "--output", str(tmp_path)]) == 1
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
            config.resolve_suite_config(tmp_path, {**data, **change})
    assert (
        main(
            [
                "suite",
                "--purpose",
                "verification",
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

    def fake(profile, notify, cancelled, *, run, provenance, tracy):
        slots.add(provenance["slot"])
        if not retrying:
            ready.wait(5)
        assert not cancelled()
        code = 0 if retrying or profile.experiment == "tiny_cnn" else 2
        save(run / "manifest.json", {"numeric_pass": code == 0, "provenance": provenance})
        return code

    retrying = False
    monkeypatch.setattr(jobs, "capture", fake)
    monkeypatch.setattr(scheduler, "capture", fake)
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 32)
    args = ["suite", "--output", str(tmp_path), "--workers", "2", "--allow-dirty"]
    assert main([*args, "--purpose", "verification", "--models", "tiny_cnn", "tiny_mlp"]) == 2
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
    assert load(retry / "suite.json")["provenance"]["purpose"] == "verification"
    assert load(retry / "suite.json")["retry_of"] == path.name
    assert list(load(retry / "suite.json")["models"]) == ["tiny_mlp"]
    assert not (retry / "results.json").exists()
    assert load(path / "suite.json") == state


@pytest.mark.parametrize(
    "size,noc,options,gib",
    [
        (32, False, {}, 5),
        (32, True, {}, 5),
        (64, True, {"const_eval_cpu": True}, 5),
        (64, True, {"conv_multiply_fusion": False}, 6),
        (64, True, {"precision": "float32"}, 6),
        (64, True, {"const_eval": False}, 6),
        (64, True, {"const_eval_cpu": False}, 9),
        (224, True, {}, 6),
        (224, False, {"conv_multiply_fusion": False}, 6),
        (224, True, {"conv_multiply_fusion": False}, 9),
        (224, False, {"const_eval_cpu": False}, 9),
        (224, True, {"const_eval_cpu": False}, 22),
        (224, True, {"const_eval_cpu": False, "conv_multiply_fusion": False}, 22),
    ],
)
def test_resnet_inference_reservations(tmp_path, size, noc, options, gib):
    profile = resolve(
        tmp_path,
        {
            "experiment": "resnet18",
            "backend": "ttsim",
            "backward": "none",
            "size": size,
            "noc": noc,
            "device_timing": True,
            "conv_multiply_fusion": True,
            **options,
        },
    )
    assert scheduler.reservation(profile) == gib


@pytest.mark.parametrize(
    "model,full_gib", [("tiny_cnn", 3), ("residual_cnn", 4), ("encoder_decoder_cnn", 4)]
)
def test_small_cnn_reservations(tmp_path, model, full_gib):
    def profile(backward, *, noc=True):
        return resolve(
            tmp_path,
            {
                "experiment": model,
                "backend": "ttsim",
                "backward": backward,
                "noc": noc,
                "device_timing": True,
            },
        )

    train = profile("native")
    assert scheduler.reservation(train) == 5
    assert scheduler.reservation(profile("native", noc=False)) == 5
    assert scheduler.reservation(profile("none")) == full_gib
    assert scheduler.reservation(profile("none", noc=False)) == 3
    assert scheduler.reservation(resolve(tmp_path, {"experiment": model, "backend": "cpu"})) == 1
    assert not scheduler.serial_training(train)
    if model == "tiny_cnn":
        assert scheduler.reservation(profile("matmul")) == 3


@pytest.mark.parametrize("workers", [1, 6])
def test_inference_launch_order_and_exclusive_training(tmp_path, monkeypatch, workers):
    def profile(variant, size, model="resnet18", backward="none", **options):
        return resolve(
            tmp_path,
            dict(
                experiment=model,
                variant=variant,
                size=size,
                backend="ttsim",
                backward=backward,
                noc=True,
                **options,
            ),
        )

    small = profile("small", 64)
    training = profile("train", 64, backward="native")
    large = profile("large", 224)
    slow = profile("device", 64, const_eval_cpu=False)
    light = profile("light", 32, model="tiny_mlp")
    profiles = [small, training, large, slow, light]
    assert [scheduler.reservation(p) for p in (small, slow, light)] == [6, 9, 3]
    assert scheduler.worker_count([training, profile("other", 224, "alexnet", "native")], 6) == 1
    state = {
        "models": {p.key: {"status": "queued"} for p in profiles},
        "provenance": {"workers": scheduler.worker_count(profiles, workers)},
        "suite_id": "test",
    }
    launches = []
    pair = threading.Barrier(2)

    def notify(event):
        if event.status == "running":
            launches.append(event.model)
            active = [p for p in profiles if state["models"][p.key]["status"] == "running"]
            assert sum(map(scheduler.reservation, active)) <= 12
            if training in active:
                assert active == [training]

    def fake(p, *args, **kwargs):
        info = kwargs["provenance"]
        assert info["reservation_gib"] == (12 if p == training else scheduler.reservation(p))
        if workers > 1 and p in (slow, light):
            pair.wait(5)  # Fill the remaining 3 GiB while larger captures wait.
        return 0

    monkeypatch.setattr(scheduler, "capture", fake)
    monkeypatch.setattr(scheduler, "memory_budget", lambda: 12)
    assert (
        scheduler.schedule(
            tmp_path, tmp_path, profiles, notify, lambda *args: False, state, False, None
        )
        == 0
    )
    order = profiles if workers == 1 else [slow, light, large, small, training]
    assert launches == [p.key for p in order]
    assert list(state["models"]) == [p.key for p in profiles]
    assert state["models"][training.key]["reservation_gib"] == 12


def test_stop_and_cancel(tmp_path, monkeypatch):
    def fake(profile, notify, cancelled, *, run, provenance, tracy):
        save(run / "manifest.json", {"status": "failed"})
        return 1

    monkeypatch.setattr(jobs, "capture", fake)
    monkeypatch.setattr(scheduler, "capture", fake)
    profiles = [resolve(tmp_path, {"experiment": name}) for name in ("tiny_mlp", "tiny_cnn")]
    for cancelled, code, expected in ((False, 1, "skipped"), (True, 130, "cancelled")):
        output = tmp_path / str(code)
        assert (
            jobs.run_job(
                output,
                profiles,
                lambda *a, **k: None,
                lambda name=None, flag=cancelled: flag,
                allow_dirty=True,
                suite={"workers": 1, "fail_fast": True},
            ).code
            == code
        )
        path = next((output / "suites").iterdir())
        assert load(path / "suite.json")["models"]["tiny_cnn"]["status"] == expected


@pytest.mark.parametrize("model", benchmark_names())
def test_fixtures(model):
    size = MODELS[model].sizes[0]
    training = model != "alexnet"
    fixture, expected = fixture_and_reference(
        model, 5, size, backward="native" if training else "none"
    )
    if model == "tiny_mlp":
        assert fixture["x"].shape == (1, size)
    if model in ("encoder_decoder_cnn", "tiny_mlp", "residual_cnn"):
        assert expected["y"].shape == fixture["x"].shape
    if training:
        assert expected["x.grad"].shape == fixture["x"].shape
    assert torch.isfinite(expected["y"]).all()
