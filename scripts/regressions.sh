#!/usr/bin/env bash
# Standalone checks in the private build's pinned CI image.
set -eo pipefail
mlir=/stack/upstream/tt-mlir
export TT_METAL_HOME="$STACK_OUTPUT/upstream/tt-metal"
export PATH="$mlir/build/bin:/opt/ttmlir-toolchain/bin:$PATH"
case "$1" in
    host)
        c++ -std=c++20 -Wall -Wextra -Werror -I"$TT_METAL_HOME/ttnn/cpp" /check.cpp -o /work/check
        exec /work/check
        ;;
    compiler)
        # TT-MLIR's P150 mock reserves one column for dispatch (10x11).
        # Slow dispatch exposes 10x12 and fails the OpModel grid check.
        unset TT_METAL_SLOW_DISPATCH_MODE TT_METAL_SIMULATOR TT_METAL_SIMULATOR_HOME
        # Run the simple ttmlir-opt | FileCheck directives in the patched
        # tests. The XLA build disables the upstream lit test configuration.
        exec python3 /checks/filecheck.py "$mlir/test/ttmlir/Dialect" "$2"
        ;;
    operator)
        source /checks/blackhole-env.sh
        # Tracy creates build/profiler/build_wasm/traces during import.
        # Keep its scratch directory separate from the read-only runtime.
        tests="$TT_METAL_HOME/tests/ttnn/unit_tests/operations/matmul"
        if [[ $2 == native_scatter ]]; then tests=""; fi
        export TT_METAL_HOME=/work
        mkdir -p "$TT_METAL_CACHE"
        exec /opt/ttmlir-toolchain/venv/bin/python -m pytest \
            -p simulator_device -p no:cacheprovider --noconftest -c /dev/null \
            --junitxml=/work/results.xml -v \
            "$tests/test_$2.py"
        ;;
    *) exit 2 ;;
esac
