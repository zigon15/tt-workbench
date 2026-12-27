"""Namespace TT-Metal's native process-safe disk cache; never rewrite its dependencies."""

from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

from tt_trace.artifacts import OUTPUT, load, save
from tt_trace.ranking import fingerprint

from .op_model import runtime_identity
from .provenance import digest

KERNELS = OUTPUT / "cache/kernels"


def cache_path(cfg, metal):
    info = cfg["provenance"]
    policy = cfg.get("kernel_cache", "shared")
    mode = "full" if cfg["noc"] else "timing" if cfg.get("device_timing") else "minimal"
    scope = policy
    if policy in ("campaign", "transient"):
        scope += "-" + fingerprint(info.get("campaign_id") or info.get("suite_id") or cfg["run_id"])
    if policy in ("isolated", "transient"):
        scope += f"-{info.get('slot', 0)}"
    identity = {
        "runtime": runtime_identity(cfg, metal),
        "profiler_count": cfg.get("profiler_program_support_count"),
        "precision": cfg.get("precision"),
        "weight_dtype": cfg.get("optimizations", {}).get("weight_dtype"),
    }
    return KERNELS / info["build_id"] / mode / fingerprint(identity) / scope


# The stack lock excludes other coordinators. Only the first and last worker
# inspect binaries. TT-Metal owns atomic publication and recipe/source checks
# while a group is running. An interrupted group leaves no trusted inventory.
_lock = Lock()
_active = {}
_interrupted = set()


def _inventory(root):
    return {
        str(file.relative_to(root)): digest(file)
        for folder, _, files in root.walk()
        for name in files
        if name.endswith((".elf", ".o"))
        for file in (folder / name,)
    }


@contextmanager
def use_cache(cfg, env):
    root = Path(env["TT_METAL_CACHE"])
    seal = root / "binaries.json"
    stats = cfg.setdefault("compilation", {})
    stats.update(kernel_cache=cfg.get("kernel_cache", "shared"), kernel_path=str(root))
    with _lock:
        if root not in _active:
            if root.exists():
                try:
                    valid = load(seal) == _inventory(root)
                except (OSError, ValueError):
                    valid = False
                if not valid:
                    root.rename(root.with_name(f"unverified-{uuid4().hex}"))
                    stats["kernel_cache_reset"] = "unverified or interrupted cache"
            root.mkdir(parents=True, exist_ok=True)
            seal.unlink(missing_ok=True)
            _active[root] = 0
        _active[root] += 1
    clean = False
    try:
        yield
        clean = True
    finally:
        with _lock:
            if not clean:
                _interrupted.add(root)
            _active[root] -= 1
            if not _active[root]:
                del _active[root]
                if root not in _interrupted:
                    save(seal, _inventory(root))
                _interrupted.discard(root)
