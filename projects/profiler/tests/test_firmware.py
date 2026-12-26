"""Exercise the runtime overlay without needing an installed TT toolchain."""

import hashlib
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
    plugin = tmp_path / "plugin"
    monkeypatch.setattr(op_model, "PLUGIN", plugin)
    metal = plugin / "tt-metal"
    (tmp_path / "logs").mkdir()
    for path, text, module, key in (
        (plugin / "pjrt_plugin_tt.so", "plugin", op_model, "PLUGIN_SHA256"),
        (tmp_path / "inputs/soc_descriptor.yaml", "soc", op_model, "SOC_SHA256"),
        (metal / op_model.P150, "harvest_mask: 192", op_model, "P150_SHA256"),
        (metal / firmware.BRISC, SOURCE, firmware, "BRISC_SHA256"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        monkeypatch.setattr(module, key, hashlib.sha256(text.encode()).hexdigest())
    (metal / "tt_metal/other").write_text("original")
    return {"noc": True, "optimizations": {}, "simulator_sha256": op_model.SIMULATOR_SHA256}


@pytest.mark.parametrize("noc,level", [(True, 0), (True, 1), (False, 2), (False, 0)])
def test_worker_overlays(tmp_path, runtime, noc, level):
    cfg = {**runtime, "noc": noc, "optimizations": {"optimization_level": level}}
    op_model.prepare_runtime(tmp_path, cfg, op_model.WHEEL / "bin/python")
    assert ("noc_firmware" in cfg) == noc
    assert ("op_model" in cfg) == bool(level)
    env = {"TT_METAL_CACHE": str(tmp_path / "cache")}
    with op_model.runtime_root(tmp_path, cfg, env):
        if not (noc or level):
            assert "TT_METAL_RUNTIME_ROOT" not in env
            return
        root = Path(env["TT_METAL_RUNTIME_ROOT"])
        assert (root / "tt_metal/other").read_text() == "original"
        assert (root / op_model.P150).read_text() == f"harvest_mask: {64 if level else 192}"
        source = (root / firmware.BRISC).read_text()
        if noc:
            digest = hashlib.sha256(source.encode()).hexdigest()
            assert cfg["noc_firmware"]["sha256"] == digest
            assert env["TT_METAL_CACHE"] == str(tmp_path / "cache/ttsim-noc" / digest)
            assert source.count("RUN_MSG_DONE") == 2
            assert source.index("DISPATCH_MODE_DEV") < source.index("RUN_MSG_DONE")
            assert source.index("RUN_MSG_DONE") < source.index("notify_dispatch_core_done")
            scope_end = source.index("continue;\n            }\n        }")
            assert scope_end < source.rindex("RUN_MSG_DONE")
        else:
            assert env["TT_METAL_CACHE"] == str(tmp_path / "cache")
            assert source == SOURCE
    assert not root.exists()
    assert (op_model.PLUGIN / "tt-metal" / firmware.BRISC).read_text() == SOURCE
    assert (tmp_path / "inputs/brisc.cc").exists() == noc


@pytest.mark.parametrize(
    "override",
    ["simulator", "plugin", "firmware", "python", "TT_METAL_RUNTIME_ROOT", "TT_PJRT_PLUGIN_DIR"],
)
def test_skip_unknown_runtime(tmp_path, runtime, monkeypatch, override):
    python = op_model.WHEEL / "bin/python"
    if override == "simulator":
        runtime["simulator_sha256"] = "different"
    elif override == "plugin":
        (op_model.PLUGIN / "pjrt_plugin_tt.so").write_text("different")
    elif override == "firmware":
        (op_model.PLUGIN / "tt-metal" / firmware.BRISC).write_text(SOURCE + "\n")
    elif override == "python":
        python = tmp_path / "python"
    else:
        monkeypatch.setenv(override, "custom")
    op_model.prepare_runtime(tmp_path, runtime, python)
    assert "noc_firmware" not in runtime
    assert not (tmp_path / "inputs/brisc.cc").exists()
