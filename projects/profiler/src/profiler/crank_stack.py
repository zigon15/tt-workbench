"""Identify the isolated Crank stack independently of the PJRT build."""

from tt_trace.artifacts import WORKSPACE

from .provenance import CRANK_ROOT, digest

LOCK = WORKSPACE / "revisions.crank.lock"
SIMULATOR = CRANK_ROOT / "upstream/tt-mlir/build/ttsim_home"
BLACKHOLE_SHA256 = "8432cd36f4d8c8fa26bec130bd66916ffbb02e2278419be4484d2dee81fa730f"


def crank_build(repos):
    pins = {
        name: revision
        for name, _, revision in (
            line.split()
            for line in LOCK.read_text().splitlines()
            if line and not line.startswith("#")
        )
    }
    for name in ("tt-mlir", "tt-metal"):
        if repos[name]["commit"] != pins[name] or repos[name]["dirty"]:
            raise ValueError(f"Expected clean TT-Crank {name} at {pins[name]}")
    mlir = CRANK_ROOT / "upstream/tt-mlir"
    metal = CRANK_ROOT / "upstream/tt-metal"
    descriptor = SIMULATOR / "soc_descriptor.yaml"
    files = [
        SIMULATOR / "libttsim.so",
        descriptor,
        mlir / "build/tt-crank/src/libtt_crank.so",
        mlir / "build/tt-crank/src/common/libtt_crank_common.so",
        mlir / "build/lib/libTTMLIRCompiler.so",
        mlir / "build/runtime/lib/libTTMLIRRuntime.so",
        metal / "build/lib/libtt_metal.so",
        metal / "build/lib/libtracy.so",
        metal / "build/lib/_ttnncpp.so",
        metal / "build/lib/libtt-umd.so",
    ]
    native = list((mlir / "tt-crank/python/tt_crank/torch").glob("_native*.so"))
    if len(native) != 1 or not all(f.is_file() for f in files):
        raise ValueError("Incomplete Crank build. Run tt-profile build crank")
    files.extend(native)
    hashes = {file.name: digest(file) for file in files}
    if hashes["libttsim.so"] != BLACKHOLE_SHA256:
        raise ValueError("Unexpected TT-Crank Blackhole simulator binary")
    if digest(descriptor) != digest(metal / "tt_metal/soc_descriptors/blackhole_140_arch.yaml"):
        raise ValueError("Unexpected TT-Crank simulator descriptor")
    return {
        "runtime": "crank",
        "pins": pins,
        "image": (CRANK_ROOT / "image.id").read_text().strip(),
        "requirements": digest(CRANK_ROOT / "requirements.lock"),
        "script": digest(WORKSPACE / "scripts/crank.sh"),
        "artifacts": hashes,
    }
