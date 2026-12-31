"""Run the supported TT-MLIR regression directives without a shell or lit site."""

import shlex
import subprocess
import sys
from pathlib import Path


def commands(test):
    for line in test.read_text().splitlines():
        if not line.startswith("// RUN:"):
            continue
        args = shlex.split(line.removeprefix("// RUN:"))
        if args[:1] != ["ttmlir-opt"] or args.count("|") != 1:
            raise ValueError(f"Unsupported test directive: {line}")
        split = args.index("|")
        if args[split + 1 : split + 3] != ["FileCheck", "%s"] or args[split - 1] != "%s":
            raise ValueError(f"Unsupported test directive: {line}")
        # XLA's checked-in P150 descriptor predates the aligned MLIR schema.
        # Generate a Blackhole descriptor with the compiler under test.
        args = [
            s.replace(
                "system-desc-path=%system_desc_path%", "mock-system-desc-arch=blackhole"
            ).replace("%s", str(test))
            for s in args
        ]
        yield args[:split], args[split + 1 :]


def main(directory, name):
    path = "TTNN/Transforms/DecomposeLayouts" if name == "sharded_readback" else "TTIR/conv2d"
    steps = list(commands(Path(directory) / path / f"{name}.mlir"))
    if not steps:
        raise ValueError("Missing FileCheck directives")
    failed = False
    for opt, check in steps:
        print(shlex.join(opt), "|", shlex.join(check), flush=True)
        result = subprocess.run(opt, stdout=subprocess.PIPE, check=False)
        if result.returncode or subprocess.run(check, input=result.stdout, check=False).returncode:
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
