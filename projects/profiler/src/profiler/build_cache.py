"""Conservative retention of generated files in verified optional TT-XLA builds."""

import json
import os
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from tt_trace.archive import disk_usage
from tt_trace.artifacts import load, save
from tt_trace.campaigns import configuration, read_campaign
from tt_trace.layout import read_stores

from . import patches
from .events import Progress
from .provenance import ALIGNED_ROOT, STACK

# Only discard reproducible build products. Retain source repositories,
# submodules, Python environments, historical build records and unknown files.
PRODUCTS = (
    "tt-xla/build",
    "tt-xla/third_party/tt-mlir/install",
    "tt-mlir/build",
    "tt-metal/build_Release",
)
KEY = re.compile("[0-9a-f]{64}")
DAY = 86400


def local(path):
    if path.resolve() != path:
        raise ValueError(f"Linked build or store path: {path}")
    return path


def references(output):
    """Include queued patches even when their first build has not started."""
    protected = set()
    suites = defaultdict(list)
    for store in read_stores(output):
        collect_references(store, protected, suites)
    return protected, suites


def collect_references(output, protected, suites):
    for kind in ("suites", "campaigns"):
        local(output / kind)
    for marker in output.glob("campaigns/*/campaign.json"):
        folder = local(marker).parent
        state = read_campaign(folder)
        if state["status"] not in ("completed", "cancelled"):
            local(folder / "configuration.json")
            configuration(folder, state)
            protected.update(state.get("builds", {}).values())
            protected.update(state.get("builds", {}).keys())
            for stage in state["stages"]:
                protected.update((stage.get("patch"), stage.get("build_id")))
    for pattern in ("suites/*/suite.json", "suites/*/reruns/*/suite.json"):
        for marker in output.glob(pattern):
            suite = load(local(marker))
            info = suite.get("provenance", {})
            key = info.get("performance_stack")
            if suite.get("status") not in ("completed", "cancelled", "failed", "mismatch") or any(
                job.get("report_pending") for job in suite.get("models", {}).values()
            ):
                protected.update((key, info.get("performance_patches", {}).get("sha256")))
            if key:
                suites[key].append((marker, suite))


def verify_products(root, inputs):
    if set(inputs["patched_trees"]) != set(STACK):
        raise ValueError("incomplete source identity")
    upstream = local(root / "upstream")
    for name in STACK:
        repo = local(upstream / name)
        if not local(repo / ".git").is_dir():
            raise ValueError(f"missing repository: {name}")
        if patches.git(repo, "rev-parse", "HEAD") != inputs["sources"][name]["commit"]:
            raise ValueError(f"changed base revision: {name}")
        tree = inputs["patched_trees"][name]
        if (
            not re.fullmatch("[0-9a-f]{40,64}", tree)
            or patches.git(repo, "diff", "--cached", "--name-only", tree, "--")
            or patches.git(repo, "diff", "--name-only", "--ignore-submodules=none")
            or patches.git(repo, "ls-files", "--others", "--exclude-standard")
        ):
            raise ValueError(f"changed patched sources: {name}")
    products = []
    for relative in PRODUCTS:
        path = local(upstream / relative)
        if not path.exists():
            continue
        repo, subdir = relative.split("/", 1)
        if (
            not path.is_dir()
            or patches.git(upstream / repo, "ls-files", "--", subdir)
            or not patches.git(upstream / repo, "check-ignore", "--", subdir + "/")
        ):
            raise ValueError(f"unexpected build contents: {relative}")
        for directory, dirs, files in os.walk(path, onerror=raise_walk_error):
            if ".git" in dirs or ".git" in files or os.path.ismount(directory):
                raise ValueError(f"embedded repository or mount: {directory}")
        products.append(path.relative_to(root))
    if not products:
        raise ValueError("no generated build directories")
    return products


def raise_walk_error(error):
    raise error


def inspect(root, output, protected, suites, cutoff):
    record = load(local(root / "build/profile-stack.json"))
    inputs = record["inputs"]
    info = inputs["performance_patches"]
    digest = info["sha256"]
    base = {k: v for k, v in inputs.items() if k not in ("patched_trees", "performance_patches")}
    if (
        record["performance_stack"] != root.name
        or patches.fingerprint({"inputs": base, "patches": digest}) != root.name
    ):
        raise ValueError("unexpected cache key")
    build_id = patches.fingerprint(record)
    if protected.intersection((root.name, digest, build_id)):
        raise ValueError("active, paused or explicitly protected")
    if not suites:
        raise ValueError("no saved suite")
    last_used = (root / "build/profile-stack.json").stat().st_mtime
    for marker, suite in suites:
        last_used = max(last_used, marker.stat().st_mtime)
        folder = marker.parent
        if folder.parent.name == "reruns":
            folder = folder.parents[1]
        if folder.name != suite["suite_id"]:
            raise ValueError("incorrect suite identity")
        provenance = suite["provenance"]
        if provenance["performance_patches"] != info or provenance["build_id"] != build_id:
            raise ValueError(f"build identity changed: {suite['suite_id']}")
        ref = {"suite": suite["suite_id"], "sha256": digest}
        patches.read_series({"patches": info["sets"], "patch_snapshot": ref}, output)
    if last_used >= cutoff:
        raise ValueError("recently used")
    return verify_products(root, inputs)


def retain(cache, output, days, *, apply=False, keep=()):
    """Caller holds the TT build lock throughout discovery and deletion."""
    if type(days) is not int or days < 1:
        raise ValueError("Retention requires at least one day")
    local(cache)
    if not cache.is_dir():
        return []
    output = Path(output).resolve()
    protected, suites = references(output)
    protected.update(keep)
    cutoff = time.time() - days * DAY
    rows = []
    for root in sorted(cache.iterdir()):
        if not KEY.fullmatch(root.name):
            continue
        row = {"key": root.name, "action": "keep", "bytes": 0}
        rows.append(row)
        try:
            products = inspect(local(root), output, protected, suites[root.name], cutoff)
            size = sum(disk_usage(root / p) for p in products)
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            row["reason"] = str(exc)
            continue
        row.update(action="eligible", bytes=size)
        if apply:
            # A partial cleanup must never be mistaken for a reusable stack.
            retained = local(cache.parent / "retained")
            retained.mkdir(exist_ok=True)
            dest = retained / f"{root.name}-{uuid4().hex}"
            root.rename(dest)
            for product in products:
                shutil.rmtree(local(dest / product))
            row.update(action="trimmed", retained=str(dest))
    return rows


def automatic(cache, output, current, notify):
    policy = cache.parent / "retention.json"
    if not policy.exists():
        return
    try:
        config = load(local(policy))
        if config["store"] != str(Path(output).resolve()):
            raise ValueError("run store differs from retention policy")
        rows = retain(cache, output, config["days"], apply=True, keep=[current])
        save(cache.parent / "retention-last.json", rows)
        count = sum(row["action"] == "trimmed" for row in rows)
        notify(Progress(f"Compiler cache retention: trimmed {count} build(s)"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        notify(Progress(f"Compiler cache retention stopped: {exc}"))


def command(args):
    from .build import build_lock

    cache = ALIGNED_ROOT / "cache/performance" if args.stack == "aligned" else patches.CACHE
    policy = cache.parent / "retention.json"
    with build_lock(True):
        if args.auto_days is not None:
            if not args.yes or args.auto_days < 0:
                raise ValueError("Use --auto-days N --yes to set retention (0 disables it)")
            local(policy)
            if args.auto_days:
                policy.parent.mkdir(parents=True, exist_ok=True)
                save(policy, {"days": args.auto_days, "store": str(args.output.resolve())})
            else:
                policy.unlink(missing_ok=True)
            print(json.dumps({"auto_days": args.auto_days, "stack": args.stack}))
            return 0
        rows = retain(cache, args.output, args.days, apply=args.yes)
        if args.json:
            print(json.dumps(rows))
        else:
            for row in rows:
                print(
                    row["key"], row["action"], row.get("reason", f"{row['bytes'] / 2**30:.2f} GiB")
                )
            if not rows:
                print("No patched builds in", cache)
    return 0
