"""Prepare per-worker TT-Metal overrides for the pinned Blackhole simulator."""

import hashlib
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from tt_trace.artifacts import METAL, OUTPUT, load, save
from tt_trace.ranking import fingerprint

from .firmware import BRISC, prepare_firmware

P150 = Path("tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_P150.yaml")
SIMULATOR_SHA256 = "98eb002f3a60374521d393da9649fbef22a5b197aad56460df72b3227d9b6be6"
SOC_SHA256 = "2aa71c2d4321c186d2958ee05a82db4c4c405c4420ed31c1d592f490994942ef"
RUNTIME_CACHE = OUTPUT / "cache/runtime"
P150_SHA256 = "b73a6384954e0166a2e835a121c40a99619fec5ee020d863a0ee43a4192b39ad"


def _matches(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def uses_compiler(cfg):
    return cfg.get("frontend") != "crank" or cfg.get("execution") != "eager"


def prepare_runtime(run, cfg, metal=None):
    """Apply per-worker replacements to known file contents only."""
    metal = metal or METAL
    # TTIR decomposition can open the mock before the optional optimiser runs.
    grid = uses_compiler(cfg) and "TTMLIR_DISABLE_MOCK_DEVICE" not in os.environ
    timing = cfg.get("device_timing", cfg["noc"])
    if not (grid or timing):
        return
    if "TT_METAL_RUNTIME_ROOT" in os.environ or "TT_PJRT_PLUGIN_DIR" in os.environ:
        return
    expected = SIMULATOR_SHA256
    if cfg.get("stack") == "aligned":
        from .crank_stack import BLACKHOLE_SHA256

        expected = BLACKHOLE_SHA256
    if cfg.get("simulator_sha256") != expected or not _matches(
        run / "inputs/soc_descriptor.yaml", SOC_SHA256
    ):
        return
    if timing:
        prepare_firmware(run, cfg, metal)
    if not grid:
        return
    descriptor = metal / P150
    if not _matches(descriptor, P150_SHA256):
        return
    # TT-Metal resolves bare names in this tree before trying the UMD example.
    custom = metal / "tt_metal/third_party/tt-cluster-descriptors"
    if any(custom.rglob(P150.name)):
        raise ValueError("Another P150 descriptor shadows the verified Blackhole mock grid")
    # The P150 mock removes two of 14 columns (mask 0xc0).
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
            # Dependency hashes must survive archiving or moving the capture.
            shutil.copyfile(replacements[item], target)
        elif any(path.is_relative_to(item) for path in replacements):
            target.mkdir()
            _overlay(item, target, replacements)
        else:
            target.symlink_to(item)


def runtime_identity(cfg, source):
    return {
        "version": 1,
        "source": str(source),
        "build_id": cfg.get("provenance", {}).get("build_id"),
        "simulator": cfg.get("simulator_sha256"),
        "descriptor": cfg.get("op_model"),
        "firmware": cfg.get("noc_firmware"),
    }


def _publish(source, replacements, identity):
    folder = RUNTIME_CACHE / fingerprint(identity)
    if not folder.exists():
        RUNTIME_CACHE.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=RUNTIME_CACHE) as tmp:
            staging = Path(tmp)
            (staging / "root").mkdir()
            _overlay(source, staging / "root", replacements)
            save(staging / "manifest.json", identity)
            try:
                staging.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
    if folder.is_symlink() or load(folder / "manifest.json") != identity:
        raise ValueError("Invalid TT-Metal overlay identity")
    root = folder / "root"
    for relative, key in ((P150, "descriptor"), (BRISC, "firmware")):
        if identity[key] and not _matches(root / relative, identity[key]["sha256"]):
            raise ValueError(f"Damaged TT-Metal runtime override: {root / relative}")
    return root


@contextmanager
def runtime_root(run, cfg, env, metal=None):
    """Keep compilation paths stable across processes using the same verified stack."""
    if cfg.get("frontend") == "crank":
        # Crank resets the runtime root on import. Its container mounts individual
        # verified files at the compiled-in paths, including for private builds.
        env.pop("TT_WORKBENCH_CRANK_P150_SHA256", None)
        if "op_model" in cfg:
            env["TT_WORKBENCH_CRANK_P150_SHA256"] = cfg["op_model"]["sha256"]
        yield
        return
    source = metal or METAL
    replacements = {}
    if "op_model" in cfg:
        replacements[source / P150] = run / "inputs" / P150.name
    if "noc_firmware" in cfg:
        replacements[source / BRISC] = run / "inputs" / BRISC.name
    if not replacements:
        yield
        return
    if cfg.get("kernel_cache") == "transient":
        with TemporaryDirectory(dir=run / "logs") as directory:
            _overlay(source, Path(directory), replacements)
            env["TT_METAL_RUNTIME_ROOT"] = directory
            yield
    else:
        env["TT_METAL_RUNTIME_ROOT"] = str(
            _publish(source, replacements, runtime_identity(cfg, source))
        )
        yield
