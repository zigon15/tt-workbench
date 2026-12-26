"""Prepare per-worker TT-Metal overrides for the pinned Blackhole simulator."""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from tt_trace.artifacts import METAL, TOOLCHAINS

from .firmware import BRISC, prepare_firmware

WHEEL = TOOLCHAINS / "tt-venv"
PLUGIN = WHEEL / "lib/python3.12/site-packages/pjrt_plugin_tt"
P150 = Path("tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_P150.yaml")
SIMULATOR_SHA256 = "98eb002f3a60374521d393da9649fbef22a5b197aad56460df72b3227d9b6be6"
PLUGIN_SHA256 = "89483ce5e03edb5c9d407007256bdfe362e683d4d04df8c4e92c18ad332c8b8a"
SOC_SHA256 = "2aa71c2d4321c186d2958ee05a82db4c4c405c4420ed31c1d592f490994942ef"
P150_SHA256 = "b73a6384954e0166a2e835a121c40a99619fec5ee020d863a0ee43a4192b39ad"


def _matches(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def prepare_runtime(run, cfg, python):
    """Apply private replacements to known file contents only."""
    local = cfg.get("provenance", {}).get("runtime") == "source"
    metal = METAL if local else PLUGIN / "tt-metal"
    grid = (
        cfg["optimizations"].get("optimization_level")
        and "TTMLIR_DISABLE_MOCK_DEVICE" not in os.environ
    )
    if not (grid or cfg["noc"]) or (not local and python != WHEEL / "bin/python"):
        return
    if "TT_METAL_RUNTIME_ROOT" in os.environ or "TT_PJRT_PLUGIN_DIR" in os.environ:
        return
    if (
        cfg.get("simulator_sha256") != SIMULATOR_SHA256
        or not _matches(run / "inputs/soc_descriptor.yaml", SOC_SHA256)
        or (not local and not _matches(PLUGIN / "pjrt_plugin_tt.so", PLUGIN_SHA256))
    ):
        return
    if cfg["noc"]:
        prepare_firmware(run, cfg, metal)
    if not grid:
        return
    descriptor = metal / P150
    if not _matches(descriptor, P150_SHA256):
        return
    # The wheel's P150 mock removes two of 14 columns (mask 0xc0).
    # PJRT's TT-Sim system descriptor specifies 13×10, so remove one (0x40).
    text = descriptor.read_text().replace("harvest_mask: 192", "harvest_mask: 64")
    (run / "inputs" / P150.name).write_text(text)
    cfg["op_model"] = {
        "descriptor": P150.name,
        "harvest_mask": 64,
        "grid_xy": [13, 10],
        "original_sha256": P150_SHA256,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def _overlay(source, root, replacements):
    """Only expand directories along the paths to replaced files."""
    for item in source.iterdir():
        target = root / item.name
        if item in replacements:
            target.symlink_to(replacements[item])
        elif any(path.is_relative_to(item) for path in replacements):
            target.mkdir()
            _overlay(item, target, replacements)
        else:
            target.symlink_to(item)


@contextmanager
def runtime_root(run, cfg, env):
    """Overlay the selected files for this worker, including on cancellation."""
    source = METAL if cfg.get("provenance", {}).get("runtime") == "source" else PLUGIN / "tt-metal"
    replacements = {}
    if "op_model" in cfg:
        replacements[source / P150] = run / "inputs" / P150.name
    if "noc_firmware" in cfg:
        replacements[source / BRISC] = run / "inputs" / BRISC.name
        cache = Path(env.get("TT_METAL_CACHE", TOOLCHAINS.parent / "cache"))
        env["TT_METAL_CACHE"] = str(cache / "ttsim-noc" / cfg["noc_firmware"]["sha256"])
    if not replacements:
        yield
        return
    with TemporaryDirectory(dir=run / "logs") as directory:
        _overlay(source, Path(directory), replacements)
        env["TT_METAL_RUNTIME_ROOT"] = directory
        yield
