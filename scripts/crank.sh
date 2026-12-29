#!/usr/bin/env bash
# Build and run the pinned Blackhole TT-Crank worker in TT-MLIR's CI image.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
tree_output=$(python3 scripts/workspace.py)
stack="$tree_output/stacks/crank"
if [[ $1 == --inside ]]; then stack=${TT_CRANK_STACK_ROOT:-$stack}; fi
mlir="$stack/upstream/tt-mlir"
metal="$stack/upstream/tt-metal"
sim=$(awk '$1=="ttsim" {print $3}' revisions.crank.lock)
if [[ $1 == build ]]; then
    mkdir -p "$stack/upstream" "$stack/home"
    while read -r name repo sha; do
        [[ $name == tt-mlir || $name == tt-metal ]] || continue
        dir="$stack/upstream/$name"
        if [[ ! -d $dir/.git ]]; then
            git init -q "$dir"
            git -C "$dir" remote add origin "https://github.com/$repo.git"
            git -C "$dir" fetch --depth=1 origin "$sha"
            git -C "$dir" checkout -q --detach "$sha"
        fi
        if [[ $(git -C "$dir" rev-parse HEAD) != "$sha" || -n $(git -C "$dir" status --porcelain) ]]; then
            echo "Expected a clean $name checkout at $sha in $dir" >&2
            exit 1
        fi
    done < revisions.crank.lock
    if [[ $(git -C "$mlir" rev-parse --is-shallow-repository) == true ]]; then
        git -C "$mlir" fetch --unshallow --tags origin "$(git -C "$mlir" rev-parse HEAD)"
    fi
    git -C "$metal" submodule update --init --recursive --depth 1
fi
if [[ $1 != --inside ]]; then
    image="ghcr.io/tenstorrent/tt-mlir/tt-mlir-ci-ubuntu-24-04:$(cd "$mlir" && bash .github/get-docker-tag.sh)"
    args=()
    installation=$stack
    mode=rw
    if [[ $1 == worker || $1 == check ]]; then mode=ro; fi
    if [[ $tree_output != "$root/output" ]]; then
        parent=${tree_output%/*}
        # Preserve the original Ninja, venv and library paths inside Podman.
        if [[ -f $mlir/build/CMakeCache.txt ]]; then
            source_dir=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$mlir/build/CMakeCache.txt")
            cached=${source_dir%/upstream/tt-mlir}
            previous=${cached%/output/stacks/crank}
            if [[ $source_dir == "$previous/output/stacks/crank/upstream/tt-mlir" &&
                  $cached != "$stack" && ${previous%/*} == "${parent%/*}" &&
                  ${previous##*/} =~ ^[a-zA-Z0-9_-]+$ ]]; then
                args+=(-e TT_CRANK_STACK_ROOT="$cached" -v "$installation:$installation:ro")
                stack=$cached
            fi
        fi
    fi
    args+=(-v "$installation:$stack:$mode")
    home="$stack/home"
    if [[ $1 == worker || $1 == check ]]; then
        args+=(--network=host --cidfile "$2/logs/container.id")
        home="$2/logs/container-home"
        mkdir -p "$home" "${TT_METAL_CACHE:?}"
        args+=(-v "$2:$2" -v "$TT_METAL_CACHE:$TT_METAL_CACHE")
        if [[ $1 == worker && ${TT_METAL_DEVICE_PROFILER:-0} == 1 ]]; then
            # Crank's native initializer resets TT_METAL_RUNTIME_ROOT. Bind only
            # the verified profiler source at its real path inside this worker.
            brisc=tt_metal/hw/firmware/src/tt-1xx/brisc.cc
            test -f "$2/inputs/brisc.cc"
            args+=(-v "$2/inputs/brisc.cc:$stack/upstream/tt-metal/$brisc:ro")
        fi
        for key in TRACY_PORT TMPDIR TT_METAL_CACHE TT_METAL_MEM_PROFILER TT_METAL_PROFILER_DIR \
            TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_MID_RUN_DUMP \
            TT_METAL_DEVICE_PROFILER_NOC_EVENTS TT_METAL_DEVICE_PROFILER_NOC_EVENTS_RPT_PATH \
            TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT \
            TT_METAL_PROFILER_NO_CACHE_OP_INFO TTNN_OP_PROFILER OMP_NUM_THREADS; do
            if [[ -v "$key" ]]; then args+=(-e "$key"); fi
        done
    fi
    if [[ $1 == build ]]; then
        args+=(--cpus="${JOBS:-2}" --memory="${CRANK_BUILD_MEMORY:-10g}")
        podman image exists "$image" || podman pull "$image"
        podman image inspect --format '{{.Id}}' "$image" > "$tree_output/stacks/crank/image.id"
    fi
    id=$(cat "$installation/image.id")
    [[ -z ${TT_WORKBENCH_IMAGE:-} || "$id" == "$TT_WORKBENCH_IMAGE" ]] || exit 1
    exec podman run --rm -v "$root:$root:ro" -w "$root" "${args[@]}" \
        -e HOME="$home" -e PYTHONDONTWRITEBYTECODE=1 -e CMAKE_BUILD_PARALLEL_LEVEL="${JOBS:-2}" \
        -e CCACHE_MAXSIZE=8G -e UV_HTTP_TIMEOUT=300 --entrypoint bash \
        "$id" scripts/crank.sh --inside "$@"
fi
shift
cd "$mlir"
export TTMLIR_VENV_DIR="$stack/venv"
if [[ $1 == build && ! -x $TTMLIR_VENV_DIR/bin/python ]]; then
    python3.12 -m venv "$TTMLIR_VENV_DIR"
    # Inherit CI's MLIR Python modules while keeping Crank's torch and numpy local.
    echo /opt/ttmlir-toolchain/venv/lib/python3.12/site-packages \
        > "$TTMLIR_VENV_DIR/lib/python3.12/site-packages/toolchain.pth"
fi
source env/activate
if [[ $1 == build ]]; then
    python -m pip install -r tt-crank/requirements.txt pytest 'nanobind>=2.2'
    cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DTTMLIR_ENABLE_CRANK=ON \
        -DTT_RUNTIME_ENABLE_PERF_TRACE=ON -DTT_CRANK_BUILD_TESTS=OFF \
        -DTTMLIR_TTMETAL_SOURCE_DIR="$metal" -DTT_CRANK_SIM_ARCH=bh \
        -DTT_CRANK_TTSIM_VERSION="$sim"
    cmake --build build --target tt_crank_python
    cmake --install build --component tt_crank_python
    python -m pip freeze > "$stack/requirements.lock"
    exit
fi
export PYTHONPATH="$root/projects/profiler/src:$root/models/src:$root/packages/tt-trace/src:$root/packages/tt-memory/src:$root/packages/tt-topology/src:$mlir/tt-crank/python:$PYTHONPATH"
export TT_CRANK_USE_SIMULATOR=1
export TT_CRANK_COMPILE_CACHE_DIR="${TT_METAL_CACHE:?}/crank/"
cd "$2"
if [[ $1 == check ]]; then exec python -m profiler.frontends.crank; fi
exec python -u -m profiler.worker
