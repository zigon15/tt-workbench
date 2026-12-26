"""Match TT-MLIR's compiler-only mock grid to the pinned Blackhole simulator."""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from tt_trace.artifacts import TOOLCHAINS

WHEEL = TOOLCHAINS / "tt-venv"
PLUGIN = WHEEL / "lib/python3.12/site-packages/pjrt_plugin_tt"
P150 = Path("tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_P150.yaml")


def prepare_grid(run, cfg, python):
    """Only adapt the tested wheel and simulator pair, never a custom installation."""
    if not cfg["optimizations"].get("optimization_level") or python != WHEEL / "bin/python":
        return
    if any(
        k in os.environ
        for k in ("TT_METAL_RUNTIME_ROOT", "TT_PJRT_PLUGIN_DIR", "TTMLIR_DISABLE_MOCK_DEVICE")
    ):
        return
    if (
        cfg.get("simulator_sha256")
        != "98eb002f3a60374521d393da9649fbef22a5b197aad56460df72b3227d9b6be6"
    ):
        return
    checks = {
        PLUGIN
        / "pjrt_plugin_tt.so": "89483ce5e03edb5c9d407007256bdfe362e683d4d04df8c4e92c18ad332c8b8a",
        PLUGIN
        / "tt-metal"
        / P150: "b73a6384954e0166a2e835a121c40a99619fec5ee020d863a0ee43a4192b39ad",
        run
        / "inputs/soc_descriptor.yaml": "2aa71c2d4321c186d2958ee05a82db4c4c405c4420ed31c1d592f490994942ef",
    }
    if any(
        not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha
        for p, sha in checks.items()
    ):
        return
    # The wheel's P150 mock removes two of 14 columns (mask 0xc0).
    # PJRT's TT-Sim system descriptor specifies 13×10, so remove one (0x40).
    text = (PLUGIN / "tt-metal" / P150).read_text()
    (run / "inputs" / P150.name).write_text(text.replace("harvest_mask: 192", "harvest_mask: 64"))
    cfg["op_model"] = {"descriptor": P150.name, "harvest_mask": 64, "grid_xy": [13, 10]}


@contextmanager
def runtime_root(run, cfg, env):
    """Overlay a single compiler descriptor for this worker, including on cancellation."""
    if "op_model" not in cfg:
        yield
        return
    with TemporaryDirectory(dir=run / "logs") as directory:
        source, root = PLUGIN / "tt-metal", Path(directory)
        for part in P150.parts:
            for item in source.iterdir():
                if item.name != part:
                    (root / item.name).symlink_to(item)
            source, root = source / part, root / part
            if source.is_dir():
                root.mkdir()
        root.symlink_to(run / "inputs" / P150.name)
        env["TT_METAL_RUNTIME_ROOT"] = directory
        yield
