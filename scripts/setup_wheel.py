#!/usr/bin/env python3
"""Install an isolated, versioned TT-XLA binary alternative for Linux x86-64."""

import hashlib
import subprocess
import tarfile
import urllib.request

from workspace import DOWNLOADS, TOOLCHAINS

VENV = TOOLCHAINS / "tt-venv"
WHEEL = (
    "https://pypi.eng.aws.tenstorrent.com/pjrt-plugin-tt/"
    "pjrt_plugin_tt-1.5.0.dev20260831000501-cp312-cp312-manylinux_2_34_x86_64.whl"
    "#sha256=bfa7dd0834abb55cf37bf2fe57214d0a1074738155175cd0e177b6e1d5408bc1"
)
# The published plugin includes a different TT-Metal revision from revisions.lock.
SFPI = "sfpi_7.69.0_x86_64_debian.txz"
SFPI_SHA256 = "b0c93362de2f69b0e4c335abd126ff59748f5dae316980d17aa1525ed523eb14"


def main():
    if not (VENV / "bin/python").exists():
        subprocess.run(["uv", "venv", "--python", "3.12", VENV], check=True)
    subprocess.run(
        ["uv", "pip", "install", "--python", VENV / "bin/python", WHEEL, "questionary==2.1.1"],
        check=True,
    )
    metal = VENV / "lib/python3.12/site-packages/pjrt_plugin_tt/tt-metal"
    if SFPI_SHA256 not in (metal / "tt_metal/sfpi-version").read_text():
        raise SystemExit("SFPI pin differs from the plugin's runtime requirement")
    if not (metal / "runtime/sfpi/compiler/bin/riscv-tt-elf-g++").is_file():
        DOWNLOADS.mkdir(parents=True, exist_ok=True)
        archive = DOWNLOADS / SFPI
        if not archive.exists():
            url = f"https://github.com/tenstorrent/sfpi/releases/download/7.69.0/{SFPI}"
            urllib.request.urlretrieve(url, archive)
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SFPI_SHA256:
                raise SystemExit(f"SFPI checksum mismatch: {archive}")
        with tarfile.open(archive) as tar:
            tar.extractall(metal / "runtime", filter="data")
    print(f"TT-XLA wheel environment: {VENV}")


if __name__ == "__main__":
    main()
