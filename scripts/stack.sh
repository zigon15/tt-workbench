#!/usr/bin/env bash
# Run the source build or the profiler in TT-XLA's matching Ubuntu 24.04 CI image.
set -eo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
output="$root/output"
private=""
if [[ ${1:-} == --performance-stack ]]; then
    private="$2"
    shift 2
    [[ "$private" == "$root/output/cache/performance/"* && -d "$private/upstream" ]] || exit 1
    output="$private"
fi
if [[ ${1:-} == --inside ]]; then output="$STACK_OUTPUT"; fi
mlir="$output/upstream/tt-mlir"
xla="$output/upstream/tt-xla"
if [[ ${1:-} != --inside ]]; then
    # The host coordinator owns provenance, build locking and per-capture paths.
    if [[ ${1:-} == run || ${1:-} == suite ]]; then
        exec uv run --locked tt-profile "$@"
    fi
    mlir_tag=$(cd "$mlir" && bash .github/get-docker-tag.sh)
    tag=$(cd "$xla" && bash .github/get-docker-tag.sh "$mlir_tag")
    image="ghcr.io/tenstorrent/tt-xla/tt-xla-ci-ubuntu-24-04:$tag"
    mkdir -p "$output/toolchains/container-home"
    workdir="$root"
    mounts=()
    if [[ -n "$private" ]]; then
        # CMake, the installed Python packages and libraries refer to these
        # absolute paths. Only this container sees the private replacements.
        output="$root/output"
        mounts+=(-v "$private/upstream:$output/upstream"
                 -v "$private/toolchains/ttsim:$output/toolchains/ttsim"
                 -v "$private/toolchains/container-home:$output/toolchains/container-home")
    fi
    # Existing CMake trees, venv scripts and native libraries embed the pre-move
    # paths. Provide those paths only inside Podman until the stack is rebuilt.
    if grep -Fq "CMAKE_HOME_DIRECTORY:INTERNAL=$root/upstream/" \
        "$xla/build/CMakeCache.txt" "$mlir/env/build/CMakeCache.txt" 2>/dev/null; then
        workdir="$root/workbench"
        mounts+=(-v "$output:$output" -v "${private:-$output}/upstream:$root/upstream"
                 -v "${private:-$output}/toolchains:$root/toolchains")
        output="$root"
    fi
    tty=()
    if [[ -t 0 && -t 1 ]]; then tty=(-it); fi
    if [[ ${1:-} == worker || ${1:-} == check ]]; then
        # The capture client runs on the host, including with an external run store.
        tty=()
        mounts+=(--network=host --cidfile "$2/logs/container.id")
        if [[ "$2" != "$root/output/"* ]]; then mounts+=(-v "$2:$2"); fi
        for key in TRACY_PORT TMPDIR TT_METAL_CACHE TT_METAL_RUNTIME_ROOT OMP_NUM_THREADS \
            TT_METAL_MEM_PROFILER TT_METAL_PROFILER_DIR TT_METAL_DEVICE_PROFILER \
            TT_METAL_DEVICE_PROFILER_NOC_EVENTS TT_METAL_DEVICE_PROFILER_NOC_EVENTS_RPT_PATH \
            TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY \
            TT_METAL_PROFILER_MID_RUN_DUMP TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT \
            TT_METAL_PROFILER_NO_CACHE_OP_INFO TTNN_OP_PROFILER XLA_HLO_DEBUG \
            TTMLIR_RUNTIME_LOGGER_FILE TTMLIR_RUNTIME_LOGGER_LEVEL PJRT_DEVICE; do
            if [[ -v "$key" ]]; then mounts+=(-e "$key"); fi
        done
    fi
    exec podman run --rm "${tty[@]}" -v "$root:$workdir" -w "$workdir" "${mounts[@]}" \
        -e STACK_OUTPUT="$output" -e HOME="$output/toolchains/container-home" \
        -e CMAKE_BUILD_PARALLEL_LEVEL="${JOBS:-16}" \
        -e LOCAL_LLVM="${LOCAL_LLVM:-0}" \
        -e CCACHE_MAXSIZE=8G -e UV_HTTP_TIMEOUT=300 --entrypoint bash "$image" \
        scripts/stack.sh --inside "$@"
fi
shift
export TTMLIR_TOOLCHAIN_DIR=/opt/ttmlir-toolchain
if [[ ${1:-} == llvm ]]; then
    export TTMLIR_TOOLCHAIN_DIR="$output/toolchains/ttmlir"
    mkdir -p "$TTMLIR_TOOLCHAIN_DIR"
    cd "$mlir"
    # ExternalProject normally clones all LLVM history. Let it clone a local
    # shallow mirror containing exactly the commit required by this toolchain.
    revision=$(sed -n 's/^set(LLVM_PROJECT_VERSION "\([a-f0-9]*\)").*/\1/p' env/CMakeLists.txt)
    mirror="$output/toolchains/llvm-$revision.git"
    if [[ ! -d "$mirror" ]]; then git init --bare -b main "$mirror"; fi
    if ! git -C "$mirror" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$mirror" fetch --depth=1 https://github.com/llvm/llvm-project.git \
            "$revision:refs/heads/main"
    fi
    export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.file://$mirror.insteadOf"
    export GIT_CONFIG_VALUE_0=https://github.com/llvm/llvm-project.git
    cmake -S env -B env/build -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
    # Build one external project at a time. Each inherits CMAKE_BUILD_PARALLEL_LEVEL.
    cmake --build env/build -j 1
    exit
fi
if [[ $LOCAL_LLVM == 1 ]]; then
    export TTMLIR_TOOLCHAIN_DIR="$output/toolchains/ttmlir"
    test -x "$TTMLIR_TOOLCHAIN_DIR/bin/mlir-opt"
fi
cd "$xla"
if [[ ${1:-} == build || ${1:-} == refresh ]]; then
    # TTMLIRVersion.cmake counts commits back to the v0.0 tag.
    if [[ $(git -C "$mlir" rev-parse --is-shallow-repository) == true ]]; then
        # Bootstrap can add a local patch commit that origin does not have.
        base=$(git -C "$mlir" rev-list --first-parent --max-parents=0 HEAD)
        git -C "$mlir" fetch --unshallow --tags origin "$base"
    fi
    # Pre-create the venv to skip the large, unrelated model-test suite.
    if [[ ! -x venv/bin/python ]]; then python3.12 -m venv venv; fi
    source venv/activate
    if [[ $1 == build || ! -f build/CMakeCache.txt ]]; then
        uv pip install -r python_package/requirements.txt \
            'cmake==4.2.1' ninja setuptools wheel 'pip<26'
    fi
    cmake -G Ninja -B build -DTTMLIR_SOURCE_DIR_OVERRIDE="$mlir" \
        -DTTMLIR_TTMETAL_SOURCE_DIR="$output/upstream/tt-metal" \
        -DTTMLIR_ENABLE_PERF_TRACE=ON -DTT_RUNTIME_DEBUG=ON
    # Nested ExternalProjects use completion stamps even when SOURCE_DIR is a
    # live checkout. Re-enter both Ninja builds; keep their object files.
    rm -f "$mlir/third_party/tt-metal/src/tt-metal-stamp/tt-metal-build" \
          "$xla/third_party/tt-mlir/src/tt-mlir-stamp/tt-mlir-build"
    cmake --build build
    exit
fi
if [[ ! -x venv/bin/python ]]; then echo "Run bash scripts/stack.sh build first" >&2; exit 1; fi
source venv/activate
cd "$root"
export PYTHONPATH="$root/projects/profiler/src:$root/experiments/src:$root/packages/tt-trace/src:$root/packages/tt-memory/src:$root/packages/tt-topology/src:$PYTHONPATH"
source scripts/blackhole-env.sh
export PYTHONPYCACHEPREFIX="$root/output/cache/python"
if [[ ${1:-} == worker || ${1:-} == check ]]; then
    cd "$2"
    if [[ $1 == check ]]; then exec python "$root/scripts/smoke.py"; fi
    # venv/activate forces ERROR; INFO identifies temporary compiler mock meshes.
    export TT_METAL_LOGGER_LEVEL=INFO
    exec python -u -m profiler.worker
fi
exec python -m profiler "$@"
