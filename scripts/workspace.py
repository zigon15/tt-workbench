"""Checkout paths for setup scripts that run before the workspace is installed."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages/tt-trace/src"))
from tt_trace.layout import output_paths, run_store, xla_root

OUTPUT, SHARED_OUTPUT = output_paths(ROOT)
RUNS = SHARED_OUTPUT / run_store(ROOT)
XLA_ROOT = xla_root(OUTPUT)

if __name__ == "__main__":
    print(XLA_ROOT if sys.argv[1:] == ["xla"] else OUTPUT)
