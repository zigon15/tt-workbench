#!/usr/bin/env python3
"""Apply the standard build's correctness fixes to locked sources, or verify them offline."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from workspace import DOWNLOADS, OUTPUT, ROOT, TOOLCHAINS, UPSTREAM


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


def fix_series(repository):
    """Only numbered, reviewed fixes belong in the standard build."""
    root = ROOT / "patches" / "fixes"
    directory = root / repository
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Missing or linked correctness fix directory: {root}")
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValueError(f"Invalid correctness fix directory: {directory}")
    legacy = root.parent / repository
    if any(legacy.glob("*.patch")):
        raise ValueError(f"Move the legacy fixes from {legacy} to {directory}")
    patches = sorted(directory.glob("*.patch"))
    for number, patch in enumerate(patches, 1):
        if (
            not patch.is_file()
            or patch.is_symlink()
            or not re.fullmatch(rf"{number:02d}-[A-Za-z0-9][A-Za-z0-9._-]*\.patch", patch.name)
        ):
            raise ValueError(f"Expected a regular {number:02d}-description.patch, found {patch}")
    return patches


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


def patch_commit(path, commit, tree):
    # The same pin and patched tree must give the same profiler build identity
    # across machines, without requiring a configured Git author or signing key.
    date = git(path, "show", "-s", "--format=%ct", commit) + " +0000"
    env = os.environ.copy()
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "TT Workbench"
        env[f"GIT_{role}_EMAIL"] = "bootstrap@workbench.invalid"
        env[f"GIT_{role}_DATE"] = date
    return git(
        path, "commit-tree", tree, "-p", commit, "-m", "build: apply workbench patches", env=env
    )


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


def check_repo(path, url, commit, tag, check_only, patches=()):
    if not path.exists() and not check_only:
        clone(path, url, commit, tag)
    if not (path / ".git").exists():
        raise ValueError(f"{path}: missing checkout")
    if git(path, "config", "--get", "remote.origin.url") != url:
        raise ValueError(f"{path}: expected origin {url}")
    # Preserve local work, including commits made directly in submodules.
    if git(path, "status", "--porcelain", "-uno", "--ignore-submodules=untracked"):
        raise ValueError(f"{path}: tracked changes or a changed submodule; inspect git status")
    modules = submodule_status(path) if (path / ".gitmodules").is_file() else []
    ensure_patches(path, commit, patches, check_only)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify pins and correctness fixes offline"
    )
    args = parser.parse_args()
    if not args.check:
        for path in (UPSTREAM, TOOLCHAINS, DOWNLOADS, OUTPUT / "runs", OUTPUT / "logs"):
            path.mkdir(parents=True, exist_ok=True)

    for line in (ROOT / "revisions.lock").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, repo, commit, *tags = line.split()
        path = UPSTREAM / name
        if (
            len(tags) > 1
            or not path.resolve().is_relative_to(UPSTREAM)
            or not re.fullmatch("[0-9a-f]{40}", commit)
        ):
            raise ValueError(f"Invalid lock entry: {line}")
        print(f"{name:12} {commit[:12]}", end="  ", flush=True)
        url = f"https://github.com/{repo}.git"
        patches = fix_series(repo.split("/")[-1])
        count = check_repo(path, url, commit, tags[0] if tags else None, args.check, patches)
        if patches:
            print(f"-> {git(path, 'rev-parse', 'HEAD')[:12]}", end="  ")
        print(f"OK (fixes: {len(patches)}, submodules: {count})")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(str(error))
