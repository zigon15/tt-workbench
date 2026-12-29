#!/usr/bin/env bash
# Run the source build or the profiler in TT-XLA's matching Ubuntu 24.04 CI image.
set -eo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
tree_output=$(python3 scripts/workspace.py)
base="$tree_output"
aligned=0
if [[ ${1:-} == --aligned ]]; then
    aligned=1
    base="$tree_output/stacks/aligned"
    shift
    if [[ ${1:-} == build || ${1:-} == configure ]]; then
        python3 scripts/bootstrap.py --stack aligned --check
    fi
fi
output="$base"
private=""
if [[ ${1:-} == --performance-stack ]]; then
    private="$2"
    shift 2
    [[ "$private" == "$base/cache/performance/"* && -d "$private/upstream" ]] || exit 1
    output="$private"
fi
if [[ ${1:-} == --inside ]]; then
    output="$STACK_OUTPUT"
    if [[ $output == */stacks/aligned ]]; then aligned=1; fi
fi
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
    if (( aligned )); then
        [[ $tag == dt-906d92a39a949921327eeb98f01a73fb81c6a6c37beab00ab8a5ea8c9033b228 ]] || {
            echo "Unrecognized aligned TT-XLA toolchain inputs" >&2
            exit 1
        }
        image="${image%:*}@sha256:20b6b63039ae600ab46ede7b754f629d93208438d3338510e2be8a14eb2e13c4"
        export JOBS="${JOBS:-4}"
    fi
    # Resolve mutable CI tags once per build. The coordinator supplies the verified
    # ID again for the build, smoke check and every worker.
    if [[ $1 == image ]]; then
        podman image exists "$image" || podman pull "$image" >&2
        exec podman image inspect --format '{{.Id}}' "$image"
    fi
    if [[ -n ${TT_WORKBENCH_IMAGE:-} ]]; then
        [[ $(podman image inspect --format '{{.Id}}' "$image") == "$TT_WORKBENCH_IMAGE" ]] || {
            echo "TT-XLA image changed after stack verification" >&2; exit 1
        }
        image=$TT_WORKBENCH_IMAGE
    fi
    workdir="$root"
    mounts=()
    mode=rw
    if [[ $1 == worker || $1 == check ]]; then mode=ro; fi
    # An existing build can be moved from a sibling worktree. Keep its source,
    # venv and Ninja paths valid inside the container. Never mount the sibling
    # itself or take an arbitrary host source from a saved CMake file.
    if [[ -f $xla/build/CMakeCache.txt ]]; then
        source_dir=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$xla/build/CMakeCache.txt")
        cached=${source_dir%/upstream/tt-xla}
        suffix="/output${base#"$tree_output"}"
        previous=${cached%"$suffix"}
        # Grouped installs can retain paths from the old primary checkout
        # or one of its former siblings. Only alias this stack's own files.
        allowed_parent=$(dirname "$(dirname "$tree_output")")
        if [[ $cached != "$base" && $cached == "$previous$suffix" &&
              $source_dir == "$cached/upstream/tt-xla" &&
              ${previous%/*} == "$allowed_parent" && ${previous##*/} =~ ^[a-zA-Z0-9_-]+$ ]]; then
            base="$cached"
        fi
    fi
    # Only bind this installation. The common output directory also contains
    # archives, environments, other compilers and unrelated captures.
    installation=$output
    output=$base
    mkdir -p "$installation/toolchains"
    mounts+=(-v "$installation/upstream:$output/upstream:$mode"
             -v "$installation/toolchains:$output/toolchains:$mode")
    if [[ -n $private && ${LOCAL_LLVM:-0} == 1 ]]; then
        # A private patch tree contains its simulator and cache, while the
        # already installed LLVM toolchain stays immutable in the base stack.
        primary=${private%/cache/performance/*}
        mounts+=(-v "$primary/toolchains/ttmlir:$output/toolchains/ttmlir:ro")
    fi
    if [[ $installation != "$output" ]]; then
        # TT-Metal runtime overlays contain absolute links to the verified host sources.
        mounts+=(-v "$installation/upstream:$installation/upstream:ro")
    fi
    if [[ $mode == rw ]]; then
        mkdir -p "$installation/toolchains/container-home"
        home="$output/toolchains/container-home"
    fi
    tty=()
    if [[ $aligned == 1 && ( $1 == build || $1 == refresh ) ]]; then
        mounts+=(--cpus="$JOBS" --memory="${ALIGNED_BUILD_MEMORY:-16g}")
    fi
    if [[ -t 0 && -t 1 ]]; then tty=(-it); fi
    if [[ ${1:-} == worker || ${1:-} == check ]]; then
        # The capture client runs on the host, including with an external run store.
        tty=()
        mounts+=(--network=host --cidfile "$2/logs/container.id")
        home="$2/logs/container-home"
        mkdir -p "$home" "${TT_METAL_CACHE:?}"
        mounts+=(-v "$2:$2" -v "$TT_METAL_CACHE:$TT_METAL_CACHE")
        if [[ -n ${TT_METAL_RUNTIME_ROOT:-} && $TT_METAL_RUNTIME_ROOT != "$2/"* ]]; then
            mounts+=(-v "$TT_METAL_RUNTIME_ROOT:$TT_METAL_RUNTIME_ROOT:ro")
        fi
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
    exec podman run --rm "${tty[@]}" -v "$root:$workdir:ro" -w "$workdir" "${mounts[@]}" \
        -e STACK_OUTPUT="$output" -e HOME="$home" -e PYTHONDONTWRITEBYTECODE=1 \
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
if [[ ${1:-} == build || ${1:-} == refresh || ${1:-} == configure ]]; then
    # TTMLIRVersion.cmake counts commits back to the v0.0 tag.
    if [[ $(git -C "$mlir" rev-parse --is-shallow-repository) == true ]]; then
        # Bootstrap can add a local patch commit that origin does not have.
        base=$(git -C "$mlir" rev-list --first-parent --max-parents=0 HEAD)
        git -C "$mlir" fetch --unshallow --tags origin "$base"
    fi
    # Pre-create the venv to skip the large, unrelated model-test suite.
    if [[ ! -x venv/bin/python ]]; then python3.12 -m venv venv; fi
    source venv/activate
    if [[ $1 == build || $1 == configure || ! -f build/CMakeCache.txt ]]; then
        overrides=()
        if (( aligned )); then
            # The nested MLIR install also selects this ABI. Reconfiguring XLA
            # must not revert to the frontend's older nanobind when Ninja skips it.
            overrides+=(--overrides "$mlir/env/pip-constraints.txt")
        fi
        uv pip install "${overrides[@]}" -r python_package/requirements.txt \
            'cmake==4.2.1' ninja setuptools wheel 'pip<26'
    fi
    cmake -G Ninja -B build -DTTMLIR_SOURCE_DIR_OVERRIDE="$mlir" \
        -DTTMLIR_TTMETAL_SOURCE_DIR="$output/upstream/tt-metal" \
        -DTTMLIR_ENABLE_PERF_TRACE=ON -DTT_RUNTIME_DEBUG=ON
    if [[ $1 == configure ]]; then
        cmake --build build --target "$xla/third_party/tt-mlir/src/tt-mlir-stamp/tt-mlir-configure"
        exit
    fi
    # Nested ExternalProjects use completion stamps even when SOURCE_DIR is a
    # live checkout. Re-enter both Ninja builds; keep their object files.
    rm -f "$mlir/third_party/tt-metal/src/tt-metal-stamp/tt-metal-build" \
          "$xla/third_party/tt-mlir/src/tt-mlir-stamp/tt-mlir-build"
    cmake --build build
    if (( aligned )); then
        uv pip freeze > build/aligned-requirements.lock
    fi
    exit
fi
if [[ ! -x venv/bin/python ]]; then echo "Run bash scripts/stack.sh build first" >&2; exit 1; fi
source venv/activate
if (( aligned )); then
    uv pip freeze | cmp - build/aligned-requirements.lock
fi
cd "$root"
export PYTHONPATH="$root/projects/profiler/src:$root/models/src:$root/packages/tt-trace/src:$root/packages/tt-memory/src:$root/packages/tt-topology/src:$PYTHONPATH"
source scripts/blackhole-env.sh
if [[ ${1:-} == worker || ${1:-} == check ]]; then
    cd "$2"
    if [[ $1 == check ]]; then exec python "$root/scripts/smoke.py"; fi
    # venv/activate forces ERROR; INFO identifies temporary compiler mock meshes.
    export TT_METAL_LOGGER_LEVEL=INFO
    exec python -u -m profiler.worker
fi
exec python -m profiler "$@"
