"""Checkout paths for setup scripts that run before the workspace is installed."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/tt-trace/src"))
from tt_trace.layout import output_paths, run_store

OUTPUT, SHARED_OUTPUT = output_paths(ROOT)
RUNS = SHARED_OUTPUT / run_store(ROOT)
UPSTREAM = OUTPUT / "upstream"
TOOLCHAINS = OUTPUT / "toolchains"
DOWNLOADS = OUTPUT / "downloads"

if __name__ == "__main__":
    print(OUTPUT)
