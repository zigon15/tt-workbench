"""Prepare an isolated patched build for all variants in a suite."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from tt_trace.artifacts import OUTPUT, WORKSPACE, load

from .events import Progress
from .process import run_stage
from .provenance import STACK, UPSTREAM, digest

PATCHES = WORKSPACE / "patches/performance"
CACHE = OUTPUT / "cache/performance"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def available():
    if not PATCHES.is_dir():
        return []
    return sorted(
        p.name
        for p in PATCHES.iterdir()
        if NAME.fullmatch(p.name) and p.is_dir() and not p.is_symlink()
    )


def import_patch(name, repo, path):
    """Copy one explicitly chosen file without replacing an existing set."""
    if not NAME.fullmatch(name) or repo not in STACK or not path.is_file():
        raise ValueError("Choose a regular file, supported repository and simple patch set name")
    data = path.read_bytes()
    if not data:
        raise ValueError("The patch is empty")
    if PATCHES.is_symlink():
        raise ValueError("The performance patch library cannot be a symlink")
    directory = PATCHES / name
    directory.mkdir(parents=True)
    (directory / repo).mkdir()
    (directory / repo / "01-imported.patch").write_bytes(data)


def validate_selection(suite):
    names = suite.get("performance_patches", [])
    if not isinstance(names, list) or not all(
        isinstance(name, str) and NAME.fullmatch(name) for name in names
    ):
        raise ValueError("performance_patches must be a list of patch set names")
    if len(set(names)) != len(names):
        raise ValueError("Choose each performance patch set only once")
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
            raise ValueError("Invalid performance patch snapshot")


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def read_series(suite, output):
    """Resolve names only within the local library or a pinned suite archive."""
    validate_selection(suite)
    names = suite["performance_patches"]
    root = PATCHES
    ref = suite.get("patch_snapshot")
    archived = None
    if ref:
        saved = output.resolve() / "suites" / ref["suite"]
        root = saved / "patches/performance"
        if root.resolve() != root or (saved / "suite.json").is_symlink():
            raise ValueError("Invalid performance patch archive path")
        meta = load(saved / "suite.json")
        archived = meta.get("provenance", {}).get("performance_patches", {})
        if meta.get("suite_id") != saved.name or archived.get("sha256") != ref["sha256"]:
            raise ValueError("Performance patch snapshot does not match the saved suite")
    if root.is_symlink():
        raise ValueError("The performance patch library cannot be a symlink")
    files = {}
    for name in names:
        directory = root / name
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(f"Missing performance patch set: {name}")
        before = len(files)
        for repo in sorted(directory.iterdir()):
            if repo.name == "README.md" and repo.is_file():
                continue
            if repo.name not in STACK or repo.is_symlink() or not repo.is_dir():
                raise ValueError(f"Unsupported patch target: {name}/{repo.name}")
            for patch in sorted(repo.iterdir()):
                if (
                    patch.is_symlink()
                    or not patch.is_file()
                    or not NAME.fullmatch(patch.name)
                    or patch.suffix != ".patch"
                ):
                    raise ValueError(f"Expected a regular .patch file: {patch}")
                files[patch.relative_to(root).as_posix()] = patch.read_bytes()
        if len(files) == before:
            raise ValueError(f"Empty performance patch set: {name}")
    manifest = [
        {"path": path, "sha256": hashlib.sha256(data).hexdigest()} for path, data in files.items()
    ]
    info = {"sets": names, "files": manifest, "sha256": fingerprint(manifest)}
    if ref and info != archived:
        raise ValueError("Saved performance patches have changed; refusing to run")
    return info, files


def archive(suite, output, folder):
    info, files = read_series(suite, output)
    for path, data in files.items():
        dest = folder / "patches/performance" / path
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
    paths = {name: [] for name in STACK}
    for entry in info["files"]:
        path = Path(entry["path"])
        archived = folder / "patches/performance" / path
        if digest(archived) != entry["sha256"]:
            raise ValueError(f"Performance patch changed during setup: {path}")
        paths[path.parts[1]].append(archived)
    notify(Progress("Validating performance patches: " + ", ".join(info["sets"])))
    trees = {}
    for name, series in paths.items():
        source = inputs["sources"][name]
        repo = UPSTREAM / name
        if (
            source["dirty"]
            or not (repo / ".git").is_dir()
            or (repo / ".git").is_symlink()
            or repo.is_symlink()
        ):
            raise ValueError(f"Performance patches require a clean standalone checkout: {repo}")
        trees[name] = check_series(repo, source["commit"], series)
    key = fingerprint({"inputs": inputs, "patches": info["sha256"]})
    root = CACHE / key
    if root.exists():
        verify_stack(root, trees)
        return root, trees
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as tmp:
        candidate = Path(tmp) / "stack"
        upstream = candidate / "upstream"
        upstream.mkdir(parents=True)
        (candidate / "toolchains/ttsim").mkdir(parents=True)
        (candidate / "build").mkdir()
        # Preserve Ninja timestamps, submodules and virtualenvs. Never hard-link
        # writable build files to the installed checkout.
        run_stage(
            folder,
            ["cp", "-a", "--reflink=auto", *(UPSTREAM / name for name in STACK), upstream],
            "Copying the standard build for performance patching",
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
