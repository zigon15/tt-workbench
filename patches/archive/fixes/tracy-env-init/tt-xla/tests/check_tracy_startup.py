"""Check TT plugin initialization in a fresh Linux TT-XLA Python interpreter."""

import os
import sys
from pathlib import Path


def main():
    if os.environ.get("PJRT_DEVICE") != "TT" or "torch_xla" in sys.modules:
        raise RuntimeError("Start a fresh TT-XLA interpreter with PJRT_DEVICE=TT")

    # An audit hook observes the actual plugin constructor and library load.
    # Never log environment values or replace the process's environment.
    loads = []
    writes = []

    def tracy_loaded():
        return "/libtracy.so" in Path("/proc/self/maps").read_text()

    def audit(event, args):
        if event == "ctypes.dlopen" and args[0]:
            if Path(os.fsdecode(args[0])).name == "pjrt_plugin_tt.so":
                loads.append((os.getenv("XLA_STABLEHLO_COMPILE"), tracy_loaded()))
        elif loads and event in ("os.putenv", "os.unsetenv"):
            writes.append((os.fsdecode(args[0]), tracy_loaded()))

    sys.addaudithook(audit)
    import torch_xla

    if torch_xla._XLAC._xla_runtime_is_initialized():
        raise RuntimeError("Expected import only, without device initialization")
    if not loads or loads[0][1] or not tracy_loaded():
        raise RuntimeError("Expected first PJRT load to bring Tracy into the process")
    print("Python environment writes after PJRT load (name, Tracy mapped):", writes)
    if loads[0][0] != "1" or os.getenv("XLA_STABLEHLO_COMPILE") != "1":
        raise AssertionError("StableHLO compilation must be enabled before loading PJRT")
    if any(key == "XLA_STABLEHLO_COMPILE" for key, _ in writes):
        raise AssertionError("TT plugin rewrote the StableHLO flag after loading PJRT")


if __name__ == "__main__":
    main()
