"""Prepare an isolated patched build for all variants in a suite."""

import hashlib
import json
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from tt_trace.artifacts import WORKSPACE, load, saved_suite
from tt_trace.patches import (
    ALIGNED_PROMOTED,
    CRANK_REPOS,
    backend_fixes,
    categories,
    fix_library,
    patch_id,
    patch_name,
)

from .events import Progress
from .process import run_stage
from .provenance import ALIGNED_ROOT, CRANK_ROOT, STACK, UPSTREAM

PATCHES = WORKSPACE / "patches/performance"
CACHE = ALIGNED_ROOT / "cache/performance"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
SECTIONS = {"performance": "performance", "candidate": "candidates", "precision": "precision"}
SPLIT = frozenset({"aligned-cnn"})
DEPENDENCIES = {
    "aligned-segmented-halo": "aligned-native-halo",
    "phase4-controls": "compiler-controls",
    "ordered-gradients": "training-forward",
    "wide-forward": "training-forward",
    "crank-pool-indices": "crank-spatial-index",
    "sdpa-precision": "sdpa-config",
}
# The old reload diff depends on the partial-sum change excluded from the shared pin.
INCOMPATIBLE_DIFFS = {
    "4fa82560c081b3e6b5fd54d447eec7c1dafcef7033016c71c3696758bcd2acfe": "requires the unavailable convolution partial-sum fix"
}
# Keep historical suite names unambiguous after promotion.
PROMOTED = frozenset(
    map(
        patch_id,
        (
            "sdpa-config",
            "residual-guard",
            "bf16-roundtrip",
            "matmul-tiles",
            "layout-safety",
            "sharded-readback",
            "shard-grid",
            "reduction-shards",
            "tracy-env-init",
            "conv-padding-order",
            "conv-halo-capacity",
            "conv-sliced-weight-packing",
        ),
    )
)


def libraries():
    return {
        kind: PATCHES if kind == "performance" else PATCHES.with_name(section)
        for kind, section in SECTIONS.items()
    }


def retired_ids():
    """Reserve archived names across categories, including historical aliases."""
    archive = PATCHES.with_name("archive")
    if archive.is_symlink():
        raise ValueError("The retired patch archive cannot be a symlink")
    names = set()
    for section in (*SECTIONS.values(), "fixes"):
        root = archive / section
        if root.is_symlink():
            raise ValueError(f"Linked retired patch directory: {root}")
        if root.is_dir():
            names.update(patch_id(p.name) for p in root.iterdir() if p.is_symlink() or p.is_dir())
    return names


def standard_ids():
    root = PATCHES.with_name("fixes")
    if not root.is_dir():
        return set()
    return {patch_id(p.name) for p in root.iterdir() if p.is_dir() and NAME.fullmatch(p.name)}


def check_active(names):
    if aligned := ALIGNED_PROMOTED.intersection(names):
        raise ValueError(
            f"{min(aligned)} is now a standard aligned backend fix; omit the optional set"
        )
    if split := SPLIT.intersection(map(patch_id, names)):
        raise ValueError(
            f"{min(split)} was split into individual candidates. "
            "Choose its components or use a saved suite snapshot."
        )
    if promoted := PROMOTED.intersection(map(patch_id, names)):
        raise ValueError(
            f"{patch_name(min(promoted))} is a reserved standard fix ID; omit the optional set"
        )
    if names and (standard := standard_ids().intersection(map(patch_id, names))):
        raise ValueError(f"{min(standard)} is a standard fix; omit the optional set")
    if names and (retired := retired_ids().intersection(map(patch_id, names))):
        raise ValueError(
            f"Retired patch set: {patch_name(min(retired))}. "
            "Use a saved suite snapshot or see patches/archive/README.md."
        )


def available(kind="performance"):
    root = libraries()[kind]
    if not root.is_dir() or root.is_symlink():
        return []
    reserved = retired_ids() | standard_ids() | PROMOTED | ALIGNED_PROMOTED | SPLIT
    return sorted(
        p.name
        for p in root.iterdir()
        if NAME.fullmatch(p.name)
        and patch_id(p.name) not in reserved
        and p.is_dir()
        and not p.is_symlink()
    )


def standard_fix(repo, name):
    """Look up a standard patch by its stable manifest ID."""
    return fix_library(PATCHES.with_name("fixes"))[f"{repo}/{name}"]


def _group_fixes(series):
    """Group selected IDs for display without changing application order or provenance."""
    groups = {}
    for key, path in series.items():
        groups.setdefault(path.parent.parent.name, []).append(key)
    return groups


def patch_catalog():
    root = PATCHES.with_name("fixes")
    # Offline patch editors can have an optional library only.
    fixes = fix_library(root) if root.exists() or root.is_symlink() else {}
    backend = backend_fixes(fixes)
    optional = {kind: available(kind) for kind in SECTIONS}
    compatibility = {}
    for names in optional.values():
        for name in names:
            try:
                _, files = read_series({"patches": [name]}, None)
                compatibility[name] = patch_targets(files)
            except (ValueError, OSError) as exc:
                compatibility[name] = {"xla": str(exc), "crank": str(exc)}
    for name, required in DEPENDENCIES.items():
        if name in compatibility:
            for frontend, reason in compatibility.get(required, {}).items():
                compatibility[name].setdefault(frontend, f"Requires {required}: {reason}")
    return {
        "fix_sets": {"xla": _group_fixes(fixes), "crank": _group_fixes(backend)},
        "patch_dependencies": DEPENDENCIES,
        "crank_fixes": list(backend),
        "standard_fixes": list(fixes),
        "candidate_patches": optional["candidate"],
        "performance_patches": optional["performance"],
        "precision_patches": optional["precision"],
        "patch_compatibility": compatibility,
    }


@lru_cache(maxsize=128)
def _mlir_paths(data):
    """Use Git's parser, including both ends of renames and deleted files."""
    paths = set()
    for options in ([], ["--reverse"]):
        result = subprocess.run(
            ["git", "apply", "--numstat", "-z", *options, "-"],
            input=data,
            capture_output=True,
            cwd=WORKSPACE,
            check=False,
        )
        if result.returncode or not result.stdout:
            raise ValueError("Cannot determine TT-MLIR targets from this diff")
        for row in result.stdout.rstrip(b"\0").split(b"\0"):
            path = os.fsdecode(row.split(b"\t", 2)[-1])
            if not Path(path).parts or Path(path).is_absolute() or ".." in Path(path).parts:
                raise ValueError(f"Invalid TT-MLIR target: {path}")
            paths.add(path)
    return sorted(paths)


def patch_targets(files):
    """Return the reason each excluded frontend cannot consume this series."""
    excluded = {}
    for key, data in files.items():
        _, repo, _ = key.split("/", 2)
        if reason := INCOMPATIBLE_DIFFS.get(hashlib.sha256(data).hexdigest()):
            return dict.fromkeys(("xla", "crank"), f"{key} {reason}")
        if repo == "ttsim":
            reason = f"{key}: both frontends require the pinned TT-Sim binary"
            return dict.fromkeys(("xla", "crank"), reason)
        if repo == "tt-xla":
            excluded["crank"] = f"{key} targets TT-XLA"
        elif repo == "tt-mlir":
            for path in _mlir_paths(data):
                if Path(path).parts[0] == "tt-crank":
                    excluded["xla"] = f"{key} modifies {path} (requires --frontend crank)"
                    break
        elif repo != "tt-metal":
            raise ValueError(f"Unsupported patch target: {key}")
    return excluded


def validate_compatibility(suite, output, frontend):
    names = suite["performance_patches"]
    for index, name in enumerate(names):
        required = DEPENDENCIES.get(name)
        if required and required not in names[:index]:
            if name == "aligned-segmented-halo":
                raise ValueError(f"{name} requires --candidate {required} first")
            raise ValueError(f"Use {required} before {name}")
    _, files = read_series(suite, output)
    if reason := patch_targets(files).get(frontend):
        raise ValueError(f"Incompatible with {frontend}: {reason}")


def local_set(name):
    """Unqualified names must select exactly one trusted directory."""
    if not NAME.fullmatch(name):
        raise ValueError("Invalid patch set name")
    check_active([name])
    matches = []
    for kind, root in libraries().items():
        if root.is_symlink():
            raise ValueError("The patch library cannot be a symlink")
        for alias in dict.fromkeys((patch_name(name), patch_id(name))):
            folder = root / alias
            if folder.is_symlink():
                raise ValueError(f"Linked patch set: {alias}")
            if folder.is_dir():
                matches.append((kind, folder))
    if len(matches) > 1:
        raise ValueError(f"Ambiguous patch set: {name}. Use unique names across patch libraries.")
    if not matches:
        raise ValueError(f"Missing optional patch set: {name}")
    return matches[0]


def import_patch(name, repo, path, *, kind="performance", frontend=None):
    """Copy one explicitly chosen file without replacing an existing set."""
    if not NAME.fullmatch(name) or repo not in STACK or not path.is_file() or path.is_symlink():
        raise ValueError("Choose a regular file, supported repository and simple patch set name")
    check_active([name])
    data = path.read_bytes()
    if not data:
        raise ValueError("The patch is empty")
    targets = patch_targets({f"{name}/{repo}/01-imported.patch": data})
    if len(targets) == 2 or frontend in targets:
        raise ValueError(targets.get(frontend) or next(iter(targets.values())))
    roots = libraries()
    if kind not in roots:
        raise ValueError("Choose candidate, performance or precision")
    if any(root.is_symlink() for root in roots.values()):
        raise ValueError("The patch library cannot be a symlink")
    for root in roots.values():
        for alias in (patch_id(name), patch_name(name)):
            if (root / alias).exists() or (root / alias).is_symlink():
                raise ValueError(f"Patch set already exists: {name}")
    directory = roots[kind] / name
    directory.mkdir(parents=True)
    (directory / repo).mkdir()
    (directory / repo / "01-imported.patch").write_bytes(data)
    (directory / "README.md").write_text(
        f"# {name}\n\n**Imported · {kind} · {repo}.** Unvalidated.\n\n"
        "## Problem\n\n<!-- Explain the trigger, cause and observed behaviour. -->\n\n"
        f"## Solution\n\n[Source patch]({repo}/01-imported.patch)\n\n"
        "<!-- Explain the mechanism, dependencies and unaffected paths. -->\n\n"
        "## Performance\n\n**Unmeasured · unknown risk.** No cost assessment recorded.\n\n"
        "<!-- Explain likely resource costs or give matched measurements. -->\n\n"
        "## Validation\n\nNo results recorded.\n\n"
        "<!-- Link the reproducer, regressions, strict checks and capture IDs. -->\n\n"
        "## Limitations\n\n<!-- Document supported stacks, layouts and unresolved cases. -->\n\n"
        "## Upstream status\n\n<!-- Link known reports and state removal criteria. -->\n"
    )


def normalize_selection(suite):
    """Accept a neutral ordered list while retaining the version 1 storage key."""
    if "patches" not in suite:
        return suite
    if "performance_patches" in suite:
        raise ValueError("Specify only one ordered patch list")
    data = dict(suite)
    data["performance_patches"] = data.pop("patches")
    return data


def validate_selection(suite):
    names = suite.get("performance_patches", [])
    if not isinstance(names, list) or not all(
        isinstance(name, str) and NAME.fullmatch(name) for name in names
    ):
        raise ValueError("Expected a list of patch set names")
    if len(set(map(patch_id, names))) != len(names):
        raise ValueError("Choose each patch set only once")
    if "patch_snapshot" in suite:
        ref = suite["patch_snapshot"]
        if not (
            names
            and isinstance(ref, dict)
            and ref.keys() == {"suite", "sha256"}
            and isinstance(ref["suite"], str)
            and NAME.fullmatch(ref["suite"])
            and isinstance(ref["sha256"], str)
            and re.fullmatch("[a-f0-9]{64}", ref["sha256"])
        ):
            raise ValueError("Invalid patch snapshot")
    else:
        check_active(names)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def snapshot_directory(folder, name, kind):
    return folder / "patches" / SECTIONS[kind] / (patch_name(name) if kind == "candidate" else name)


def referenced_fixes(path):
    """Pin reusable fixes by content. Archived suites always store the actual patch bytes."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Invalid candidate fix manifest: {path}")
    fixes = load(path)
    if not isinstance(fixes, dict) or not fixes:
        raise ValueError(f"Expected pinned standard fixes in {path}")
    library = fix_library(PATCHES.with_name("fixes"))
    for relative, expected in fixes.items():
        repo, _, name = relative.partition("/")
        if repo not in STACK or not NAME.fullmatch(name) or not name.endswith(".patch"):
            raise ValueError(f"Invalid standard fix: {relative}")
        file = library.get(relative)
        if not file:
            raise ValueError(f"Missing standard fix: {relative}")
        data = file.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Standard fix changed: {relative}")
        yield relative, data


def read_series(suite, output, *, kinds=None):
    """Resolve names only within the local library or a pinned suite archive."""
    suite = normalize_selection(suite)
    validate_selection(suite)
    ref = suite.get("patch_snapshot")
    names = suite["performance_patches"]
    if not ref:
        names = list(map(patch_id, names))
    archived = None
    if ref:
        saved = saved_suite(output, ref["suite"])
        if saved.resolve() != saved or (saved / "suite.json").is_symlink():
            raise ValueError("Invalid patch archive path")
        meta = load(saved / "suite.json")
        provenance = meta.get("provenance", {})
        archived = provenance.get("performance_patches", {})
        if meta.get("suite_id") != saved.name or archived.get("sha256") != ref["sha256"]:
            raise ValueError("Patch snapshot does not match the saved suite")
        saved_kinds = categories(provenance)
    files = {}
    for name in names:
        if ref:
            # All legacy archives used patches/performance, even for candidate fixes.
            kind = saved_kinds.get(name)
            if kind not in libraries():
                raise ValueError(f"Invalid archived patch set: {name}")
            location = kind if "patch_categories" in provenance else "performance"
            directory = snapshot_directory(saved, name, location)
            if directory.resolve() != directory or not directory.is_dir():
                raise ValueError(f"Missing or linked patch archive: {name}")
        else:
            kind, directory = local_set(name)
        if kinds is not None:
            kinds[name] = kind
        selected = {}
        for repo in sorted(directory.iterdir()):
            if repo.name == "README.md" and repo.is_file():
                continue
            if not ref and kind == "candidate" and repo.name == "fixes.json":
                selected.update(referenced_fixes(repo))
                continue
            if repo.name not in STACK or repo.is_symlink() or not repo.is_dir():
                raise ValueError(f"Unsupported patch target: {name}/{repo.name}")
            for patch in sorted(repo.iterdir()):
                # Standalone candidate regressions travel with their fix on
                # promotion. Only actual patches belong to the build identity.
                if (
                    not ref
                    and kind == "candidate"
                    and patch.name == "tests"
                    and patch.is_dir()
                    and not patch.is_symlink()
                ):
                    continue
                if (
                    patch.is_symlink()
                    or not patch.is_file()
                    or not NAME.fullmatch(patch.name)
                    or patch.suffix != ".patch"
                ):
                    raise ValueError(f"Expected a regular .patch file: {patch}")
                key = f"{repo.name}/{patch.name}"
                if key in selected:
                    raise ValueError(f"Duplicate patch target: {key}")
                selected[key] = patch.read_bytes()
        if not selected:
            raise ValueError(f"Empty patch set: {name}")
        for key in sorted(selected):
            files[f"{name}/{key}"] = selected[key]
    manifest = [
        {"path": path, "sha256": hashlib.sha256(data).hexdigest()} for path, data in files.items()
    ]
    info = {"sets": names, "files": manifest, "sha256": fingerprint(manifest)}
    if ref and info != archived:
        raise ValueError("Saved patches have changed; refusing to run")
    return info, files


def archive(suite, output, folder, *, kinds=None):
    kinds = {} if kinds is None else kinds
    info, files = read_series(suite, output, kinds=kinds)
    for path, data in files.items():
        name, relative = path.split("/", 1)
        dest = snapshot_directory(folder, name, kinds[name]) / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return info


def git(repo, *args, env=None):
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", repo, *args],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"{repo.name}: git {args[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def check_series(repo, commit, paths):
    """Validate dependent patches in order, without writing even objects to the source."""
    if git(repo, "rev-parse", "HEAD") != commit:
        raise ValueError(f"{repo.name} changed before patch preparation")
    with TemporaryDirectory() as tmp:
        env = dict(
            os.environ,
            GIT_INDEX_FILE=str(Path(tmp) / "index"),
            GIT_OBJECT_DIRECTORY=tmp,
            GIT_ALTERNATE_OBJECT_DIRECTORIES=str(repo / ".git/objects"),
        )
        git(repo, "read-tree", commit, env=env)
        for path in paths:
            # Archived experiments may have since become standard fixes.
            # Check the ordered candidate tree, leaving saved snapshots intact.
            try:
                git(repo, "apply", "--cached", "--check", "--reverse", path, env=env)
            except ValueError:
                pass
            else:
                raise ValueError(
                    f"Cannot apply {path}: change already present. Check the standard build "
                    "and earlier patches, or reproduce the suite on its original base."
                )
            try:
                git(repo, "apply", "--cached", "--whitespace=error", path, env=env)
            except ValueError as exc:
                raise ValueError(f"Cannot apply {path}: {exc}") from exc
        return git(repo, "write-tree", env=env)


def verify_stack(root, trees):
    for name, tree in trees.items():
        repo = root / "upstream" / name
        if (
            repo.resolve() != root.parent.resolve() / root.name / "upstream" / name
            or (repo / ".git").is_symlink()
            or not (repo / ".git").is_dir()
            or git(repo, "write-tree") != tree
            or git(repo, "diff", "--name-only", "--ignore-submodules=none")
            or git(repo, "ls-files", "--others", "--exclude-standard")
        ):
            raise ValueError(f"Patched build sources changed: {repo}. Clear this build's cache.")


def prepare_sources(folder, inputs, info, notify, cancelled):
    """Keep patched build objects at their original paths inside the container."""
    crank = inputs.get("runtime") == "crank"
    paths = {name: [] for name in (CRANK_REPOS if crank else STACK)}
    source_dir = CRANK_ROOT / "upstream" if crank else UPSTREAM
    cache = CRANK_ROOT / "cache/performance" if crank else CACHE
    kinds = load(folder / "suite.json")["provenance"]["patch_categories"]
    files = {}
    for entry in info["files"]:
        path = Path(entry["path"])
        if path.parts[1] not in paths:
            raise ValueError(f"Unsupported patch target: {path}")
        if path.parts[1] == "ttsim":
            raise ValueError("Aligned stacks require the verified TT-Sim release binary")
        directory = snapshot_directory(folder, path.parts[0], kinds[path.parts[0]])
        archived = directory / path.parts[1] / path.name
        if archived.resolve() != archived:
            raise ValueError(f"Patch changed during setup: {path}")
        files[entry["path"]] = archived.read_bytes()
        if hashlib.sha256(files[entry["path"]]).hexdigest() != entry["sha256"]:
            raise ValueError(f"Patch changed during setup: {path}")
        paths[path.parts[1]].append(archived)
    # Recheck the immutable bytes, including imported and pinned series.
    if reason := patch_targets(files).get("crank" if crank else "xla"):
        raise ValueError(reason)
    notify(Progress("Validating optional patches: " + ", ".join(map(patch_name, info["sets"]))))
    trees = {}
    for name, series in paths.items():
        source = inputs["sources"][name]
        repo = source_dir / name
        if (
            source["dirty"]
            or not (repo / ".git").is_dir()
            or (repo / ".git").is_symlink()
            or repo.is_symlink()
        ):
            raise ValueError(f"Optional patches require a clean standalone checkout: {repo}")
        trees[name] = check_series(repo, source["commit"], series)
    key = fingerprint({"inputs": inputs, "patches": info["sha256"]})
    root = cache / key
    if root.exists():
        verify_stack(root, trees)
        return root, trees
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        candidate = Path(tmp) / "stack"
        upstream = candidate / "upstream"
        upstream.mkdir(parents=True)
        (candidate / "toolchains/ttsim").mkdir(parents=True)
        (candidate / "build").mkdir()
        # Preserve Ninja timestamps, submodules and virtualenvs. Never hard-link
        # writable build files to the installed checkout.
        run_stage(
            folder,
            ["cp", "-a", "--reflink=auto", *(source_dir / name for name in paths), upstream],
            "Copying the standard build for optional patches",
            notify,
            cancelled,
        )
        if crank:
            (candidate / "home").mkdir()
            run_stage(
                folder,
                [
                    "cp",
                    "-a",
                    "--reflink=auto",
                    CRANK_ROOT / "venv",
                    CRANK_ROOT / "image.id",
                    CRANK_ROOT / "requirements.lock",
                    candidate,
                ],
                "Copying the verified TT-Crank environment",
                notify,
                cancelled,
            )
        for name, series in paths.items():
            repo = upstream / name
            if git(repo, "rev-parse", "--show-toplevel") != str(repo):
                raise ValueError(f"Unexpected checkout location for patched build: {repo}")
            git(repo, "update-index", "--refresh")
            for path in series:
                git(repo, "apply", "--index", "--whitespace=error", path)
        verify_stack(candidate, trees)
        candidate.rename(root)
    return root, trees
