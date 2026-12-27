#!/usr/bin/env python3
"""Build Blackhole TT-Sim, verify its PCI ID, and stage it for TT-Metal."""

import argparse
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from workspace import OUTPUT

TARGET = Path("src/_out/release_bh/libttsim.so")
ALIGNED = OUTPUT / "stacks/aligned"
BLACKHOLE_SHA256 = "8432cd36f4d8c8fa26bec130bd66916ffbb02e2278419be4484d2dee81fa730f"


def aligned_library():
    """Use the exact release binary staged by the pinned TT-Crank build."""
    library = ALIGNED / "downloads/libttsim_bh-v1.10.8.so"
    library.parent.mkdir(parents=True, exist_ok=True)
    if not library.exists():
        url = "https://github.com/tenstorrent/ttsim/releases/download/v1.10.8/libttsim_bh.so"
        with tempfile.TemporaryDirectory(dir=library.parent) as tmp:
            file = Path(tmp) / library.name
            with urllib.request.urlopen(url, timeout=120) as source, file.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            if hashlib.sha256(file.read_bytes()).hexdigest() != BLACKHOLE_SHA256:
                raise ValueError("Unexpected Blackhole TT-Sim release")
            file.replace(library)
    if hashlib.sha256(library.read_bytes()).hexdigest() != BLACKHOLE_SHA256:
        raise ValueError(f"Unexpected Blackhole TT-Sim binary: {library}")
    return library


def check_device(library):
    sim = ctypes.CDLL(str(library))
    sim.libttsim_init.restype = None
    sim.libttsim_exit.restype = None
    sim.libttsim_pci_config_rd32.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    sim.libttsim_pci_config_rd32.restype = ctypes.c_uint32
    sim.libttsim_init()
    try:
        device = sim.libttsim_pci_config_rd32(0, 0)
    finally:
        sim.libttsim_exit()
    if device != 0xB1401E52:
        raise SystemExit(f"Unexpected PCI identification register: {device:#010x}")
    print("TT-Sim: Blackhole (PCI 1e52:b140)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--aligned", action="store_true")
    args = parser.parse_args()
    output = args.output or (ALIGNED if args.aligned else OUTPUT)
    if args.aligned != output.resolve().is_relative_to(ALIGNED):
        parser.error("Aligned simulator and output directory must match")
    SIM = output / "upstream/ttsim"
    DESCRIPTOR = output / "upstream/tt-metal/tt_metal/soc_descriptors/blackhole_140_arch.yaml"
    DEST = output / "toolchains/ttsim/blackhole"
    jobs = os.environ.get("JOBS") or "16"
    if args.aligned:
        binary = aligned_library()
    else:
        subprocess.run(["./make.py", "-j", jobs, TARGET], cwd=SIM, check=True)
        binary = SIM / TARGET
    check_device(binary)
    # This TT-Metal version looks for the descriptor beside the shared object.
    DEST.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DESCRIPTOR, DEST / "soc_descriptor.yaml")
    library = shutil.copy2(binary, DEST / "libttsim.so")
    print(f"TT_METAL_SIMULATOR={library}")
