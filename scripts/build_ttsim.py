#!/usr/bin/env python3
"""Build Blackhole TT-Sim, verify its PCI ID, and stage it for TT-Metal."""

import argparse
import ctypes
import os
import shutil
import subprocess
from pathlib import Path

from workspace import OUTPUT

TARGET = Path("src/_out/release_bh/libttsim.so")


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
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    SIM = output / "upstream/ttsim"
    DESCRIPTOR = output / "upstream/tt-metal/tt_metal/soc_descriptors/blackhole_140_arch.yaml"
    DEST = output / "toolchains/ttsim/blackhole"
    jobs = os.environ.get("JOBS") or "16"
    subprocess.run(["./make.py", "-j", jobs, TARGET], cwd=SIM, check=True)
    check_device(SIM / TARGET)
    # This TT-Metal version looks for the descriptor beside the shared object.
    DEST.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DESCRIPTOR, DEST / "soc_descriptor.yaml")
    library = shutil.copy2(SIM / TARGET, DEST / "libttsim.so")
    print(f"TT_METAL_SIMULATOR={library}")
