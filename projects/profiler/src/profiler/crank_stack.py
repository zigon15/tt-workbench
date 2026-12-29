"""Identify the isolated Crank stack independently of the PJRT build."""

import subprocess
import sys

from tt_trace.artifacts import WORKSPACE, load, save
from tt_trace.patches import CRANK_REPOS, aligned_fixes, backend_fixes

from .provenance import CRANK_ROOT, digest, git

LOCK = WORKSPACE / "revisions.aligned.lock"
RECORD = CRANK_ROOT / "build/profile-stack.json"
SIMULATOR = CRANK_ROOT / "upstream/tt-mlir/build/ttsim_home"
BLACKHOLE_SHA256 = "8432cd36f4d8c8fa26bec130bd66916ffbb02e2278419be4484d2dee81fa730f"


def source_identity():
    """Reconstruct the selected trees offline, independently of the build record."""
    result = subprocess.run(
        [sys.executable, "-B", "scripts/bootstrap.py", "--stack", "crank", "--check"],
        cwd=WORKSPACE,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"TT-Crank source verification failed: {result.stderr.strip()}")
    pins = {
        name: tags[0] if name == "ttsim" else revision
        for name, _, revision, *tags in (
            line.split()
            for line in LOCK.read_text().splitlines()
            if line and not line.startswith("#")
        )
        if name in (*CRANK_REPOS, "ttsim")
    }
    fixes = backend_fixes(aligned_fixes(WORKSPACE / "patches/fixes"))
    sources = {}
    for name in CRANK_REPOS:
        path = CRANK_ROOT / "upstream" / name
        commit, tree = git(path, "rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines()
        sources[name] = {"commit": commit, "tree": tree}
    return {
        "pins": pins,
        "sources": sources,
        "standard_fixes": [{"path": key, "sha256": digest(path)} for key, path in fixes.items()],
    }


def build_record():
    identity = source_identity()
    return {
        "runtime": "crank",
        **identity,
        "image": (CRANK_ROOT / "image.id").read_text().strip(),
        "requirements": digest(CRANK_ROOT / "requirements.lock"),
        "script": digest(WORKSPACE / "scripts/crank.sh"),
        "artifacts": artifacts(CRANK_ROOT),
    }


def artifacts(root):
    # The Python module and Metal's build symlink use absolute container paths.
    # Follow the physical build products inside the selected copy on the host.
    mlir = root / "upstream/tt-mlir"
    metal = root / "upstream/tt-metal"
    simulator = mlir / "build/ttsim_home"
    descriptor = simulator / "soc_descriptor.yaml"
    files = [
        simulator / "libttsim.so",
        descriptor,
        mlir / "build/tt-crank/src/libtt_crank.so",
        mlir / "build/tt-crank/src/common/libtt_crank_common.so",
        mlir / "build/lib/libTTMLIRCompiler.so",
        mlir / "build/runtime/lib/libTTMLIRRuntime.so",
        metal / "build_Release/lib/libtt_metal.so",
        metal / "build_Release/lib/libtracy.so",
        metal / "build_Release/lib/_ttnncpp.so",
        metal / "build_Release/lib/libtt-umd.so",
    ]
    native = list((mlir / "tt-crank/python/tt_crank/torch").glob("_native*.so"))
    if len(native) != 1:
        raise ValueError("Incomplete Crank build. Run tt-profile build crank")
    files.append(mlir / "build/tt-crank/src/torch" / native[0].name)
    if not all(f.is_file() and f.resolve().is_relative_to(root) for f in files):
        raise ValueError("Missing or external Crank artifact. Run tt-profile build crank")
    hashes = {file.name: digest(file) for file in files}
    if hashes["libttsim.so"] != BLACKHOLE_SHA256:
        raise ValueError("Unexpected TT-Crank Blackhole simulator binary")
    if digest(descriptor) != digest(metal / "tt_metal/soc_descriptors/blackhole_140_arch.yaml"):
        raise ValueError("Unexpected TT-Crank simulator descriptor")
    return hashes


def install_crank(command):
    """Publish a receipt only after a successful locked build and source check."""
    RECORD.unlink(missing_ok=True)
    code = subprocess.run(command, cwd=WORKSPACE, check=False).returncode
    if not code:
        record = build_record()
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        save(RECORD, record)
    return code


def crank_build(repos):
    if not RECORD.is_file() or RECORD.is_symlink():
        raise ValueError("Missing verified Crank build. Run tt-profile build crank")
    record = build_record()
    for name, source in record["sources"].items():
        if repos[name]["dirty"] or repos[name]["commit"] != source["commit"]:
            raise ValueError(f"TT-Crank sources changed: {name}")
    if load(RECORD) != record:
        raise ValueError("TT-Crank sources or artifacts changed. Run tt-profile build crank")
    return record
