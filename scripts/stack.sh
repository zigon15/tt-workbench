#!/usr/bin/env bash
# Run the source build or the profiler in TT-XLA's matching Ubuntu 24.04 CI image.
set -eo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
output="$root/output"
if [[ ${1:-} == --inside ]]; then output="$STACK_OUTPUT"; fi
mlir="$output/upstream/tt-mlir"
xla="$output/upstream/tt-xla"
if [[ ${1:-} != --inside ]]; then
    mlir_tag=$(cd "$mlir" && bash .github/get-docker-tag.sh)
    tag=$(cd "$xla" && bash .github/get-docker-tag.sh "$mlir_tag")
    image="ghcr.io/tenstorrent/tt-xla/tt-xla-ci-ubuntu-24-04:$tag"
    mkdir -p "$output/toolchains/container-home"
    workdir="$root"
    mounts=()
    # Existing CMake trees, venv scripts and native libraries embed the pre-move
    # paths. Provide those paths only inside Podman until the stack is rebuilt.
    if grep -Fq "CMAKE_HOME_DIRECTORY:INTERNAL=$root/upstream/" \
        "$xla/build/CMakeCache.txt" "$mlir/env/build/CMakeCache.txt" 2>/dev/null; then
        workdir="$root/workbench"
        mounts=(-v "$output:$output" -v "$output/upstream:$root/upstream"
                -v "$output/toolchains:$root/toolchains")
        output="$root"
    fi
    tty=()
    if [[ -t 0 && -t 1 ]]; then tty=(-it); fi
    exec podman run --rm "${tty[@]}" -v "$root:$workdir" -w "$workdir" "${mounts[@]}" \
        -e STACK_OUTPUT="$output" -e HOME="$output/toolchains/container-home" \
        -e CMAKE_BUILD_PARALLEL_LEVEL="${JOBS:-4}" \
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
    cmake --build env/build -j 1
    exit
fi
if [[ $LOCAL_LLVM == 1 ]]; then
    export TTMLIR_TOOLCHAIN_DIR="$output/toolchains/ttmlir"
    test -x "$TTMLIR_TOOLCHAIN_DIR/bin/mlir-opt"
fi
cd "$xla"
if [[ ${1:-} == build ]]; then
    # TTMLIRVersion.cmake counts commits back to the v0.0 tag.
    if [[ $(git -C "$mlir" rev-parse --is-shallow-repository) == true ]]; then
        git -C "$mlir" fetch --unshallow --tags origin "$(git -C "$mlir" rev-parse HEAD)"
    fi
    # Pre-create the venv to skip the large, unrelated model-test suite.
    if [[ ! -x venv/bin/python ]]; then python3.12 -m venv venv; fi
    source venv/activate
    uv pip install -r python_package/requirements.txt questionary==2.1.1 \
        'cmake==4.2.1' ninja setuptools wheel 'pip<26'
    cmake -G Ninja -B build -DTTMLIR_SOURCE_DIR_OVERRIDE="$mlir" \
        -DTTMLIR_TTMETAL_SOURCE_DIR="$output/upstream/tt-metal" \
        -DTTMLIR_ENABLE_PERF_TRACE=ON -DTT_RUNTIME_DEBUG=ON
    cmake --build build
    exit
fi
if [[ ! -x venv/bin/python ]]; then echo "Run bash scripts/stack.sh build first" >&2; exit 1; fi
source venv/activate
cd "$root"
export PYTHONPATH="$root/projects/profiler/src:$root/experiments/src:$root/packages/tt-trace/src:$root/packages/tt-topology/src:$PYTHONPATH"
source scripts/blackhole-env.sh
export PYTHONPYCACHEPREFIX="$root/output/cache/python"
exec python -m profiler "$@"
