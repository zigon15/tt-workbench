"""Checkout paths for setup scripts that run before the workspace is installed."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
UPSTREAM = OUTPUT / "upstream"
TOOLCHAINS = OUTPUT / "toolchains"
DOWNLOADS = OUTPUT / "downloads"
