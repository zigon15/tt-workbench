"""Exercise the runtime overlay without needing an installed TT toolchain."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from profiler import firmware, op_model

SOURCE = """    while (1) {
        {
            DeviceZoneScopedMainN("BRISC-FW");
            uint32_t go_message_index = mailboxes->go_message_index;
            mailboxes->go_messages[go_message_index].signal = RUN_MSG_DONE;
            DEVICE_PRINT_KERNEL_FINISHED();

            if (launch_msg_address->kernel_config.mode == DISPATCH_MODE_DEV) {
                notify_dispatch_core_done(dispatch_addr, noc_index);
            }
        }
    }

    return 0;
}
"""


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    for name in ("TT_METAL_RUNTIME_ROOT", "TT_PJRT_PLUGIN_DIR", "TTMLIR_DISABLE_MOCK_DEVICE"):
        monkeypatch.delenv(name, raising=False)
    metal = tmp_path / "tt-metal"
    monkeypatch.setattr(op_model, "METAL", metal)
    monkeypatch.setattr(op_model, "RUNTIME_CACHE", tmp_path / "cache/runtime")
    (tmp_path / "logs").mkdir()
    for path, text, module, key in (
        (tmp_path / "inputs/soc_descriptor.yaml", "soc", op_model, "SOC_SHA256"),
        (metal / op_model.P150, "harvest_mask: 192", op_model, "P150_SHA256"),
        (metal / firmware.BRISC, SOURCE, firmware, "BRISC_SHA256"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        monkeypatch.setattr(module, key, hashlib.sha256(text.encode()).hexdigest())
    (metal / "tt_metal/other").write_text("original")
    return {"noc": True, "optimizations": {}, "simulator_sha256": op_model.SIMULATOR_SHA256}


@pytest.mark.parametrize("noc", [False, True])
@pytest.mark.parametrize("level", [0, 1, 2])
def test_worker_overlays(tmp_path, runtime, noc, level):
    cfg = {**runtime, "noc": noc, "optimizations": {"optimization_level": level}}
    op_model.prepare_runtime(tmp_path, cfg)
    assert ("noc_firmware" in cfg) == noc
    assert cfg["op_model"]["grid_xy"] == [13, 10]
    assert cfg["op_model"]["original_sha256"] == op_model.P150_SHA256
    env = {"TT_METAL_CACHE": str(tmp_path / "cache")}
    with op_model.runtime_root(tmp_path, cfg, env):
        root = Path(env["TT_METAL_RUNTIME_ROOT"])
        assert (root / "tt_metal/other").read_text() == "original"
        assert (root / op_model.P150).read_text() == "harvest_mask: 64"
        assert (op_model.METAL / op_model.P150).read_text() == "harvest_mask: 192"
        source = (root / firmware.BRISC).read_text()
        if noc:
            digest = hashlib.sha256(source.encode()).hexdigest()
            assert cfg["noc_firmware"]["sha256"] == digest
            assert source.count("RUN_MSG_DONE") == 2
            assert source.index("DISPATCH_MODE_DEV") < source.index("RUN_MSG_DONE")
            assert source.index("RUN_MSG_DONE") < source.index("notify_dispatch_core_done")
            scope_end = source.index("continue;\n            }\n        }")
            assert scope_end < source.rindex("RUN_MSG_DONE")
        else:
            assert env["TT_METAL_CACHE"] == str(tmp_path / "cache")
            assert source == SOURCE
    assert root.exists()
    assert (op_model.METAL / firmware.BRISC).read_text() == SOURCE
    assert (tmp_path / "inputs/brisc.cc").exists() == noc


@pytest.mark.parametrize(
    "execution,noc,level,private",
    [
        ("eager", False, None, False),
        ("compiled", False, None, False),
        ("compiled", False, 0, False),
        ("regional", False, 0, True),
        ("compiled", True, 1, False),
        ("compiled", False, 2, True),
    ],
)
def test_crank_worker_mounts(tmp_path, runtime, monkeypatch, execution, noc, level, private):
    from profiler import crank_stack, runner
    from profiler.build import TracyTools
    from profiler.provenance import digest

    root = tmp_path / "stack"
    (root / "upstream").mkdir(parents=True)
    (root / "upstream/tt-metal").symlink_to(op_model.METAL)
    sim = root / "upstream/tt-mlir/build/ttsim_home" if private else tmp_path / "sim"
    sim.mkdir(parents=True)
    (sim / "soc_descriptor.yaml").write_text("soc")
    monkeypatch.setattr(crank_stack, "SIMULATOR", tmp_path / "sim")
    monkeypatch.setattr(runner, "stack_root", lambda _: root)
    monkeypatch.setattr(firmware, "ALIGNED_BRISC_SHA256", digest(op_model.METAL / firmware.BRISC))
    cfg = {
        **runtime,
        "frontend": "crank",
        "execution": execution,
        "stack": "aligned",
        "experiment": "tiny_mlp",
        "optimizations": {} if level is None else {"optimization_level": level},
        "device_timing": True,
        "noc": noc,
        "provenance": {"artifacts": {"libttsim.so": crank_stack.BLACKHOLE_SHA256}},
    }
    if private:
        cfg["provenance"]["performance_stack"] = "private"
    tools = TracyTools(Path("capture"), Path("csvexport"), None, "0.14.1")
    runner.prepare(tmp_path, cfg, tools)
    assert digest(tmp_path / "inputs/brisc.cc") == cfg["noc_firmware"]["sha256"]
    assert (op_model.METAL / firmware.BRISC).read_text() == SOURCE
    key = "TT_WORKBENCH_CRANK_P150_SHA256"
    env = {key: "stale"}
    with op_model.runtime_root(tmp_path, cfg, env):
        assert "TT_METAL_RUNTIME_ROOT" not in env
        if execution != "eager":
            assert env[key] == digest(tmp_path / "inputs" / op_model.P150.name)
            assert cfg["op_model"]["grid_xy"] == [13, 10]
        else:
            assert key not in env and "op_model" not in cfg
    assert (op_model.METAL / op_model.P150).read_text() == "harvest_mask: 192"
    monkeypatch.setattr(firmware, "ALIGNED_BRISC_SHA256", "different")
    cfg.pop("noc_firmware")
    with pytest.raises(ValueError, match="verified Blackhole"):
        runner.prepare(tmp_path, cfg, tools)
    if execution != "eager":
        cfg.update(device_timing=False, noc=False)
        cfg.pop("op_model")
        shadow = (
            op_model.METAL / "tt_metal/third_party/tt-cluster-descriptors/bh" / op_model.P150.name
        )
        shadow.parent.mkdir(parents=True)
        shadow.write_text("another descriptor")
        with pytest.raises(ValueError, match="shadows"):
            runner.prepare(tmp_path, cfg, tools)
        shadow.unlink()
        (op_model.METAL / op_model.P150).write_text("unknown revision")
        with pytest.raises(ValueError, match="verified Blackhole P150"):
            runner.prepare(tmp_path, cfg, tools)


def test_default_and_explicit_levels_share_verified_descriptor(tmp_path, runtime):
    configs = [dict(runtime, noc=False, optimizations={})]
    configs.extend(
        dict(runtime, noc=False, optimizations={"optimization_level": n}) for n in range(3)
    )
    for cfg in configs:
        op_model.prepare_runtime(tmp_path, cfg)
        assert cfg["op_model"]["grid_xy"] == [13, 10]
    assert all(cfg["op_model"] == configs[0]["op_model"] for cfg in configs)


@pytest.mark.parametrize("override", ["descriptor", "soc", "TTMLIR_DISABLE_MOCK_DEVICE"])
def test_grid_requires_verified_mock(tmp_path, runtime, monkeypatch, override):
    if override == "descriptor":
        (op_model.METAL / op_model.P150).write_text("unknown")
    elif override == "soc":
        (tmp_path / "inputs/soc_descriptor.yaml").write_text("unknown")
    else:
        monkeypatch.setenv(override, "1")
    op_model.prepare_runtime(tmp_path, runtime)
    assert "op_model" not in runtime
    assert not (tmp_path / "inputs" / op_model.P150.name).exists()
    assert ("noc_firmware" in runtime) == (override != "soc")


def test_xla_rejects_shadowed_grid_before_publishing(tmp_path, runtime):
    custom = op_model.METAL / "tt_metal/third_party/tt-cluster-descriptors/bh"
    custom.mkdir(parents=True)
    (custom / op_model.P150.name).write_text("another descriptor")
    with pytest.raises(ValueError, match="shadows"):
        op_model.prepare_runtime(tmp_path, runtime)
    assert "op_model" not in runtime


def test_stable_overlay_is_independent_of_capture(tmp_path, runtime):
    op_model.prepare_runtime(tmp_path, runtime)

    def open_overlay(cfg):
        env = {}
        with op_model.runtime_root(tmp_path, cfg, env):
            return Path(env["TT_METAL_RUNTIME_ROOT"])

    with ThreadPoolExecutor(6) as pool:
        roots = set(pool.map(open_overlay, [runtime] * 6))
    (root,) = roots
    assert root != open_overlay({**runtime, "provenance": {"build_id": "other"}})
    assert not open_overlay({**runtime, "kernel_cache": "transient"}).exists()
    (tmp_path / "inputs/brisc.cc").unlink()
    assert open_overlay(runtime) == root and (root / firmware.BRISC).is_file()
    (root / firmware.BRISC).write_text("damaged")
    with pytest.raises(ValueError, match="Damaged"):
        open_overlay(runtime)


@pytest.mark.parametrize(
    "override",
    ["simulator", "firmware", "TT_METAL_RUNTIME_ROOT", "TT_PJRT_PLUGIN_DIR"],
)
def test_skip_unknown_runtime(tmp_path, runtime, monkeypatch, override):
    if override == "simulator":
        runtime["simulator_sha256"] = "different"
    elif override == "firmware":
        (op_model.METAL / firmware.BRISC).write_text(SOURCE + "\n")
    else:
        monkeypatch.setenv(override, "custom")
    op_model.prepare_runtime(tmp_path, runtime)
    assert "noc_firmware" not in runtime
    assert not (tmp_path / "inputs/brisc.cc").exists()
    assert ("op_model" in runtime) == (override == "firmware")
