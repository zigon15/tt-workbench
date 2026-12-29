"""Optional offline TT-NPE analysis shared by the profiler and Trace Explorer."""

import os
import shutil
import subprocess
import sys
from hashlib import sha256

from ..artifacts import OUTPUT, TOOLCHAINS

REVISION = "df6b7e744f9bced39d713d6c758c051f11c09a65"
ROUTING_PATCH = "1f7dd2a6a6d93e2341b4cb02a240742885a1e7776c4a48e7dc82ec0244fa8d09"
BUILD = f"{REVISION}-{sys.implementation.cache_tag}-{ROUTING_PATCH[:12]}"
PREFIX = TOOLCHAINS / "tt-npe" / BUILD
CACHE = OUTPUT / "cache/npe"
MODEL = "share/tt_npe/device/models/blackhole.yaml"
MODEL_HASH = "19fa51a171e19f1219718bbde020a28c4c0d3bdca6854a0ff5b343833168fb90"
CLI = "bin/tt_npe.py"
RESOLUTIONS = (32, 8, 1)


def environment(prefix):
    return dict(os.environ, TT_NPE_DEVICE_MODEL_CONFIG_DIR=str((prefix / MODEL).parent))


def check(prefix=PREFIX):
    for program in ("prlimit", "zstd"):
        if not shutil.which(program):
            raise ValueError(f"TT-NPE requires {program} on PATH")
    if not all((prefix / name).is_file() for name in (CLI, MODEL)):
        raise ValueError("TT-NPE is unavailable. Run tt-profile npe setup.")
    if sha256((prefix / MODEL).read_bytes()).hexdigest() != MODEL_HASH:
        raise ValueError(f"Unexpected Blackhole model at {prefix / MODEL}")
    subprocess.run(
        [sys.executable, "-I", prefix / CLI, "--help"],
        env=environment(prefix),
        check=True,
        stdout=subprocess.DEVNULL,
    )
