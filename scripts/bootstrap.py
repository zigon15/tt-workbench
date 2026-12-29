#!/usr/bin/env python3
"""Apply the standard build's correctness fixes to locked sources, or verify them offline."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from workspace import OUTPUT, ROOT, RUNS

from tt_trace.patches import CRANK_REPOS, backend_fixes, fix_library


def git(path, *args, env=None):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", path, *args], text=True, env=env
    ).rstrip()


def clone(path, url, commit, tag):
    # Fetch only the pinned revision. Git on Ubuntu 24.04 predates clone --revision.
    # Publish the checkout only after a successful fetch, so retries are safe.
    with TemporaryDirectory(dir=path.parent, prefix=".fetch-") as tmp:
        git(tmp, "init", "-q")
        git(tmp, "remote", "add", "origin", url)
        ref = f"refs/tags/{tag}:refs/tags/{tag}" if tag else commit
        git(tmp, "fetch", "--depth=1", "--no-tags", "origin", ref)
        if git(tmp, "rev-parse", "FETCH_HEAD^{commit}") != commit:
            raise ValueError(f"{url}: {tag} does not match the locked commit")
        git(tmp, "checkout", "-q", "--detach", commit)
        Path(tmp).rename(path)


def submodule_status(path):
    modules = git(path, "submodule", "status", "--recursive").splitlines()
    for line in modules:
        if not line.startswith((" ", "-")):
            raise ValueError(f"{path}: unexpected submodule revision or conflict: {line}")
    return modules


def fix_series(rows, stack):
    """Check the whole library before changing any checkout."""
    root = ROOT / "patches" / "fixes"
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Missing or linked correctness fix directory: {root}")
    repos = {repo.split("/")[-1] for _, repo, *_ in rows}
    for repo in repos:
        legacy = root.parent / repo
        if any(legacy.glob("*.patch")) or any(legacy.glob("*/*.patch")):
            raise ValueError(f"Move the legacy fixes from {legacy} to {root / repo}")
    library = fix_library(root)
    registered = {p.parent for series in library.values() for p in series.values()}
    for repo in repos:
        directory = root / repo
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError(f"Invalid correctness fix directory: {directory}")
        if not directory.exists():
            continue
        for folder in directory.iterdir():
            if folder in registered:
                continue
            if folder.name == "README.md" and folder.is_file() and not folder.is_symlink():
                continue
            if folder.name == "tests" and folder.is_dir() and not folder.is_symlink():
                continue
            raise ValueError(f"Expected a regular registered fix directory, found {folder}")
    selected = {}
    fixes = backend_fixes(library["aligned"]) if stack == "crank" else library[stack]
    for name, patch in fixes.items():
        repo = name.split("/")[0]
        if repo not in repos:
            raise ValueError(f"Missing source pin for {name}")
        selected.setdefault(repo, []).append(patch)
    return selected


def patched_tree(path, commit, patches, check_only):
    """Resolve the entire series against the pin before touching the checkout."""
    with TemporaryDirectory(prefix="workbench-patches-") as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        if check_only:
            # Keep even the candidate blobs and trees out of the real repository.
            objects = Path(tmp) / "objects"
            objects.mkdir()
            env["GIT_OBJECT_DIRECTORY"] = str(objects)
            env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = git(
                path, "rev-parse", "--path-format=absolute", "--git-path", "objects"
            )
        git(path, "read-tree", commit, env=env)
        for patch in patches:
            try:
                git(path, "apply", "--cached", "--whitespace=error", patch, env=env)
            except subprocess.CalledProcessError as error:
                raise ValueError(f"{path}: cannot apply {patch} to {commit}") from error
        return git(path, "write-tree", env=env)


def patch_commit(path, commit, tree, *, check_only=False):
    # The same pin and patched tree must give the same profiler build identity
    # across machines, without requiring a configured Git author or signing key.
    date = git(path, "show", "-s", "--format=%ct", commit) + " +0000"
    env = os.environ.copy()
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "TT Workbench"
        env[f"GIT_{role}_EMAIL"] = "bootstrap@workbench.invalid"
        env[f"GIT_{role}_DATE"] = date
    args = ("commit-tree", tree, "-p", commit, "-m", "build: apply workbench patches")
    if not check_only:
        return git(path, *args, env=env)
    with TemporaryDirectory(prefix="workbench-commit-") as tmp:
        env["GIT_OBJECT_DIRECTORY"] = tmp
        env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = git(
            path, "rev-parse", "--path-format=absolute", "--git-path", "objects"
        )
        return git(path, *args, env=env)


def ensure_patches(path, commit, patches, check_only):
    head = git(path, "rev-parse", "HEAD")
    if head != commit and (not patches or git(path, "merge-base", commit, head) != commit):
        raise ValueError(f"{path}: found {head}, expected {commit}")
    if not patches:
        return

    tree = patched_tree(path, commit, patches, check_only)
    current = git(path, "rev-parse", "HEAD^{tree}")
    if current == tree:
        return  # Also accept equivalent local fixes committed on top of the pin.
    if check_only:
        raise ValueError(f"{path}: fixes missing or out of date; run scripts/bootstrap.py")
    if head != commit and (
        git(path, "branch", "--show-current") or head != patch_commit(path, commit, current)
    ):
        raise ValueError(f"{path}: local commits differ from the patches; inspect git log")

    # Never move a local branch or overwrite untracked files, even ignored ones.
    target = patch_commit(path, commit, tree)
    git(path, "checkout", "-q", "--detach", "--no-overwrite-ignore", target)


def check_repo(path, url, commit, tag, check_only, patches=(), *, strict=False):
    if not path.exists() and not check_only:
        clone(path, url, commit, tag)
    if not (path / ".git").exists():
        raise ValueError(f"{path}: missing checkout")
    if git(path, "config", "--get", "remote.origin.url") != url:
        raise ValueError(f"{path}: expected origin {url}")
    # Preserve local work, including commits made directly in submodules.
    status = (
        ("-uall", "--ignore-submodules=none")
        if strict
        else ("-uno", "--ignore-submodules=untracked")
    )
    if git(path, "status", "--porcelain", *status):
        if strict:
            raise ValueError(f"{path}: expected clean TT-Crank sources, including submodules")
        raise ValueError(f"{path}: tracked changes or a changed submodule; inspect git status")
    modules = submodule_status(path) if (path / ".gitmodules").is_file() else []
    ensure_patches(path, commit, patches, check_only)
    if strict and patches:
        tree = git(path, "rev-parse", "HEAD^{tree}")
        if git(path, "rev-parse", "HEAD") != patch_commit(path, commit, tree, check_only=True):
            raise ValueError(f"{path}: expected the deterministic TT-Crank patch commit")
    if not check_only and any(line.startswith("-") for line in modules):
        git(
            path,
            "submodule",
            "update",
            "--init",
            "--recursive",
            "--depth=1",
            "--filter=blob:none",
            "--jobs=4",
        )
        modules = submodule_status(path)
    for line in modules:
        if line.startswith("-"):
            raise ValueError(f"{path}: missing submodule: {line}")
    return len(modules)


def entries(lock):
    for line in lock.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            yield line.split()


def aligned_entries():
    rows = list(entries(ROOT / "revisions.aligned.lock"))
    original = {row[0]: row[1:3] for row in entries(ROOT / "revisions.lock")}
    if sorted(row[0] for row in rows) != sorted(["tt-xla", "tt-mlir", "tt-metal", "ttsim", "sfpi"]):
        raise ValueError("Incomplete or duplicate aligned source pins")
    for name, repo, sha, *tags in rows:
        if name == "tt-xla" and [repo, sha] != original[name]:
            raise ValueError("Aligned TT-XLA must match the reference frontend")
        if repo != f"tenstorrent/{name}" or not re.fullmatch("[0-9a-f]{40}", sha):
            raise ValueError(f"Invalid aligned source: {name}")
        if name == "ttsim" and tags != ["v1.10.8"]:
            raise ValueError("Unexpected aligned simulator version")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stack", choices=("reference", "aligned", "crank"), default="reference")
    parser.add_argument(
        "--check", action="store_true", help="verify pins and correctness fixes offline"
    )
    args = parser.parse_args()
    aligned = args.stack != "reference"
    output = OUTPUT / "stacks" / args.stack if aligned else OUTPUT
    upstream = output / "upstream"
    rows = aligned_entries() if aligned else list(entries(ROOT / "revisions.lock"))
    if args.stack == "crank":
        rows = [row for row in rows if row[0] in CRANK_REPOS]
    series = fix_series(rows, args.stack)
    if not args.check:
        for path in (
            upstream,
            output / "toolchains",
            output / "downloads",
            RUNS,
            output / "logs",
        ):
            path.mkdir(parents=True, exist_ok=True)

    for name, repo, commit, *tags in rows:
        path = upstream / name
        if (
            len(tags) > 1
            or not path.resolve().is_relative_to(upstream)
            or not re.fullmatch("[0-9a-f]{40}", commit)
        ):
            raise ValueError(f"Invalid lock entry: {name} {commit}")
        print(f"{name:12} {commit[:12]}", end="  ", flush=True)
        url = f"https://github.com/{repo}.git"
        patches = series.get(repo.split("/")[-1], [])
        count = check_repo(
            path,
            url,
            commit,
            tags[0] if tags else None,
            args.check,
            patches,
            strict=args.stack == "crank",
        )
        if patches:
            print(f"-> {git(path, 'rev-parse', 'HEAD')[:12]}", end="  ")
        print(f"OK (fixes: {len(patches)}, submodules: {count})")
    if aligned:
        metal = upstream / "tt-metal"
        if (
            git(metal, "rev-parse", "HEAD:tt_metal/third_party/tracy")
            != "9c3ca7e5fe48cecf90aa518c82552aae706cf110"
        ):
            raise ValueError("Unexpected aligned Tracy revision")
        if "sfpi_version='7.79.0'" not in (metal / "tt_metal/sfpi-version").read_text():
            raise ValueError("Unexpected aligned SFPI revision")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(str(error))
