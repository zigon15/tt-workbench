#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in capture csvexport; do
    dir="toolchains/tracy/$tool"
    targets=("tracy-$tool")
    options=()
    if [[ $tool == csvexport ]]; then
        options+=("-DCMAKE_PROJECT_tracy-csvexport_INCLUDE=$PWD/scripts/tracy-memory.cmake")
        targets+=(tracy-memory)
    fi
    cmake -G Ninja -S "upstream/tt-metal/tt_metal/third_party/tracy/$tool" -B "$dir" \
        -DCMAKE_BUILD_TYPE=Release -DNO_FILESELECTOR=ON -DNO_LTO=ON \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 "${options[@]}"
    cmake --build "$dir" --target "${targets[@]}" -j "${JOBS:-4}"
done
