#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output=$(python3 scripts/workspace.py)

# The offline reader uses Qt and YAML. Leave training and native PJRT libraries out.
uv run --locked --isolated --no-dev --package tt-trace-explorer --with pyinstaller==6.22.3 pyinstaller \
    --onefile --name trace-explorer --paths projects/trace-explorer/src \
    --paths packages/tt-trace/src --paths packages/tt-topology/src --paths packages/tt-memory/src \
    --specpath "$output/build" --workpath "$output/build/pyinstaller" --distpath "$output/dist" \
    --exclude-module torch --exclude-module numpy --log-level WARN \
    projects/trace-explorer/src/tt_explorer/command.py
