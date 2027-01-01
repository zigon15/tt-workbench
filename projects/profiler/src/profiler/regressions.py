"""Run standalone checks on the exact private build recorded by a saved suite."""

import os
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from tt_trace.artifacts import SHARED_OUTPUT, WORKSPACE, load, resolve_suite, save
from tt_trace.patches import CRANK_REPOS

from . import build, patches, workspace
from .process import run_stage
from .provenance import STACK, digest
from .scheduler import memory_budget
from .snapshots import Store, safe_directory

MEMORY_GIB = 5
CHECKS = {
    "aligned-native-halo": ("compiler", ("halo_batch", "halo_native")),
    "aligned-native-readback": ("compiler", ("sharded_readback",)),
    "aligned-segmented-halo": ("host", ("segmented_halo",)),
    "aligned-native-matmul": (
        "operator",
        (
            "block_sharded_transpose_a",
            "reuse_transpose_a",
            "reuse_transpose_b",
            "mcast_transpose_b",
        ),
    ),
}
HOST_TEST = "patches/candidates/aligned-segmented-halo/tt-metal/tests/test_segmented_halo.cpp"
SCATTER_TEST = "patches/candidates/crank-native-scatter/tt-metal/tests/test_native_scatter.py"
CHECKS["crank-native-scatter"] = ("operator", ("native_scatter",))
INSTALL = "upstream/tt-xla/third_party/tt-mlir/install"


def selection(names, only):
    checks = [
        (kind, name)
        for patch, (kind, tests) in CHECKS.items()
        if patch in names and (not only or kind == only)
        for name in tests
    ]
    if not checks:
        raise ValueError("No matching standalone regressions for this suite")
    return checks


def verified_build(folder, only):
    suite = load(folder / "suite.json")
    p = suite["provenance"]
    crank = p.get("frontend") == "crank"
    key = p.get("performance_stack", "")
    if (
        suite["suite_id"] != folder.name
        or suite["status"] not in ("completed", "mismatch", "failed")
        or suite.get("source_changed")
        or suite.get("mixed_revisions")
        or p.get("frontend") not in ("xla", "crank")
        or p.get("runtime") != ("crank" if crank else "source")
        or p.get("stack") != "aligned"
        or not re.fullmatch("[0-9a-f]{64}", key)
    ):
        raise ValueError("Expected a finished, private aligned TT-XLA or TT-Crank suite")
    root = build.stack_root(p)
    if root.resolve() != root:
        raise ValueError("Linked private build")
    record = load(folder / "build.json")
    inputs = record["inputs"]
    info = inputs["performance_patches"]
    checks = selection(info["sets"], only)
    base = {k: v for k, v in inputs.items() if k not in ("performance_patches", "patched_trees")}
    if (
        patches.fingerprint(record) != p["build_id"]
        or record != load(root / "build/profile-stack.json")
        or record["performance_stack"] != key
        or patches.fingerprint({"inputs": base, "patches": info["sha256"]}) != key
        or not re.fullmatch("[0-9a-f]{64}", p["image"])
        or inputs["patched_trees"] != p["patched_trees"]
        or set(p["patched_trees"]) != set(CRANK_REPOS if crank else STACK)
        or info != p["performance_patches"]
    ):
        raise ValueError("Private build identity or artifacts changed")
    patches.verify_stack(root, p["patched_trees"])
    if crank:
        from . import crank_stack

        if (
            record["image"] != p["image"]
            or (root / "image.id").read_text().strip() != p["image"]
            or digest(root / "requirements.lock") != record["requirements"]
            or crank_stack.artifacts(root) != record["artifacts"]
        ):
            raise ValueError("Private Crank build identity or artifacts changed")
        if any(kind != "host" for kind, _ in checks):
            raise ValueError(
                "The Crank build lacks ttmlir-opt and standalone TT-NN bindings; select --only host for geometry checks"
            )
    else:
        if (
            inputs["image"] != p["image"]
            or build.artifacts(root) != record["artifacts"]
            or digest(root / "upstream/tt-xla/build/aligned-requirements.lock")
            != record["environment_sha256"]
        ):
            raise ValueError("Private build identity or artifacts changed")
        if build.image_id(root) != p["image"]:
            raise ValueError("Private build image changed")
    source = p["isolation"]
    store = Store(SHARED_OUTPUT)
    manifest = store.verify(source["snapshot_id"])
    if manifest["source_sha256"] != source["source_sha256"]:
        raise ValueError("Suite source identity changed")
    _, files = store.metadata(source["snapshot_id"])
    ref = {"suite": folder.name, "sha256": info["sha256"]}
    kinds = {}
    patches.read_series(
        {"patches": info["sets"], "patch_snapshot": ref}, folder.parent.parent, kinds=kinds
    )
    for entry in info["files"]:
        name = entry["path"].split("/")[0]
        path = f"patches/{patches.SECTIONS[kinds[name]]}/" + entry["path"]
        if files.get(path, {}).get("sha256") != entry["sha256"]:
            raise ValueError(f"Candidate differs from suite source: {path}")
    if ("host", "segmented_halo") in checks and files[HOST_TEST]["sha256"] != digest(
        WORKSPACE / HOST_TEST
    ):
        raise ValueError("Host regression differs from suite snapshot")
    if ("operator", "native_scatter") in checks and files[SCATTER_TEST]["sha256"] != digest(
        WORKSPACE / SCATTER_TEST
    ):
        raise ValueError("Scatter regression differs from suite snapshot")
    return root, p, checks


def container(root, image, work, kind, name):
    # Mount only the private installation and frozen checks. Never grant a test
    # write access to the suite, the compiler tree or the snapshot.
    install = f"/stack/{INSTALL}"
    metal = f"{install}/tt-metal"
    toolchain = "/opt/ttmlir-toolchain"
    jobs = os.environ.get("JOBS", "1")
    env = {
        "HOME": "/work",
        "LD_LIBRARY_PATH": f"{install}/lib:{toolchain}/lib",
        "PYTHONPATH": (
            f"{metal}/ttnn:{metal}/tools:/checks:"
            "/stack/upstream/tt-xla/venv/lib/python3.12/site-packages"
        ),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "STACK_OUTPUT": "/stack",
        "TT_METAL_RUNTIME_ROOT": metal,
        "TT_METAL_CACHE": "/work/cache",
        "TT_METAL_LOGGER_LEVEL": "ERROR",
        "OMP_NUM_THREADS": "1",
        "CMAKE_BUILD_PARALLEL_LEVEL": jobs,
    }
    mounts = [(root, "/stack"), (WORKSPACE / "scripts", "/checks")]
    if kind == "host":
        mounts.append((WORKSPACE / HOST_TEST, "/check.cpp"))
    if name == "native_scatter":
        mounts.append((WORKSPACE / SCATTER_TEST, "/test_native_scatter.py"))
        env["TT_CRANK_USE_SIMULATOR"] = "1"
    return [
        "podman",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        f"--memory={MEMORY_GIB}g",
        f"--cpus={jobs}",
        "-w",
        "/work",
        "-v",
        f"{work}:/work:rw",
        *(arg for src, dest in mounts for arg in ("-v", f"{src}:{dest}:ro")),
        *(arg for k, v in env.items() for arg in ("-e", f"{k}={v}")),
        "--entrypoint",
        "bash",
        image,
        "/checks/regressions.sh",
        kind,
        name,
    ]


def operator_result(path):
    try:
        cases = ElementTree.parse(path).findall(".//testcase")
    except (OSError, ElementTree.ParseError) as exc:
        raise ValueError(f"Missing or invalid pytest results: {path}") from exc
    # Pytest emits an unnamed synthetic testcase for collection failures.
    failed = [
        case.get("name") or "collection"
        for case in cases
        if not case.get("name")
        or any(case.find(tag) is not None for tag in ("error", "failure", "skipped"))
    ]
    tests = sum(bool(case.get("name")) for case in cases)
    return {"tests": tests, "failed": failed, "passed": bool(tests) and not failed}


def run_check(folder, root, image, kind, name, notify):
    row = {"kind": kind, "name": name, "passed": False}
    with TemporaryDirectory(dir=folder) as temp:
        work = Path(temp)
        try:
            run_stage(
                folder,
                container(root, image, work, kind, name),
                f"Checking {name}",
                notify,
                lambda: False,
                log_name=name,
            )
            row["passed"] = True
        except (RuntimeError, OSError) as exc:
            row["error"] = str(exc)
        if kind == "operator":
            xml = work / "results.xml"
            if xml.is_file() and not xml.is_symlink():
                saved = folder / f"{name}.xml"
                xml.rename(saved)
                try:
                    result = operator_result(saved)
                    row.update(result, passed=row["passed"] and result["passed"])
                except ValueError as exc:
                    row.update(passed=False, error=str(exc))
            else:
                row["passed"] = False
                row.setdefault("error", "No pytest results")
    return row


def command(args, notify):
    if not workspace.current():
        raise ValueError("Standalone regressions require a frozen snapshot")
    folder = resolve_suite(args.output, args.suite_id, linked=False)
    if folder.parent != args.output / "suites":
        raise ValueError("Select a suite in the current store")
    with build.build_lock(True):
        root, p, checks = verified_build(folder, args.only)
        if memory_budget() < MEMORY_GIB:
            raise ValueError(
                f"Standalone tests require {MEMORY_GIB} GiB of available worker memory"
            )
        parent = safe_directory(folder / "regressions")
        attempt = parent / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        attempt.mkdir()
        (attempt / "logs").mkdir()
        workspace.retain(attempt)
        print(workspace.destination(attempt), flush=True)
        report = {
            "suite_id": folder.name,
            "build_id": p["build_id"],
            "image": p["image"],
            "suite_snapshot": p["isolation"]["snapshot_id"],
            "runner_snapshot": workspace.current()["snapshot_id"],
            "only": args.only,
            "status": "running",
            "checks": [],
            "memory_gib": MEMORY_GIB,
            "tools": {
                path: digest(root / path)
                for kind, path in (
                    ("compiler", "upstream/tt-mlir/build/bin/ttmlir-opt"),
                    ("operator", f"{INSTALL}/tt-metal/ttnn/ttnn/_ttnn.so"),
                )
                if any(k == kind for k, _ in checks)
            },
        }
        path = attempt / "report.json"
        save(path, report)
        try:
            for kind, name in checks:
                row = run_check(attempt, root, p["image"], kind, name, notify)
                report["checks"].append(row)
                save(path, report)
                print(
                    name, "passed" if row["passed"] else "failed", row.get("error", ""), flush=True
                )
            passed = all(row["passed"] for row in report["checks"])
            report["status"] = "passed" if passed else "failed"
        finally:
            if report["status"] == "running":
                report["status"] = "incomplete"
            save(path, report)
        print(path)
        return 0 if passed else 2
