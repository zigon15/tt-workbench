# Source from Bash after building TT-Sim. These settings affect this shell only.
_tt_output="${STACK_OUTPUT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)/output}"
export TT_METAL_HOME="$_tt_output/upstream/tt-metal"
export TT_METAL_SIMULATOR_HOME="$_tt_output/toolchains/ttsim/blackhole"
export TT_METAL_SIMULATOR="$TT_METAL_SIMULATOR_HOME/libttsim.so"
export TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_DISABLE_SFPLOADMACRO=1
export ARCH_NAME=blackhole
unset _tt_output
