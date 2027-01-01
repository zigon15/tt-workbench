#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-xla}" in
    xla) base=$(python3 scripts/workspace.py xla) ;;
    crank) base="$(python3 scripts/workspace.py)/stacks/crank" ;;
    *) echo "Expected xla or crank" >&2; exit 1 ;;
esac
dest="$base/toolchains/tracy"
mkdir -p "$dest"
for tool in capture csvexport; do
    dir="$base/build/tracy/$tool"
    targets=("tracy-$tool")
    options=()
    if [[ $tool == csvexport ]]; then
        options+=("-DCMAKE_PROJECT_tracy-csvexport_INCLUDE=$PWD/scripts/tracy-memory.cmake")
        targets+=(tracy-memory)
    fi
    cmake -G Ninja -S "$base/upstream/tt-metal/tt_metal/third_party/tracy/$tool" -B "$dir" \
        -DCMAKE_BUILD_TYPE=Release -DNO_FILESELECTOR=ON -DNO_LTO=ON \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 "${options[@]}"
    cmake --build "$dir" --target "${targets[@]}" -j "${JOBS:-16}"
    for target in "${targets[@]}"; do
        install -m 755 "$dir/$target" "$dest/$target"
    done
done
