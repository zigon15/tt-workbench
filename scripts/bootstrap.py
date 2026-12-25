#!/usr/bin/env python3
"""Fetch the locked upstream sources or check an existing workspace offline."""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from workspace import DOWNLOADS, OUTPUT, ROOT, TOOLCHAINS, UPSTREAM


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).rstrip()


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


def check_repo(path, url, commit, tag, check_only):
    if not path.exists() and not check_only:
        clone(path, url, commit, tag)
    if not (path / ".git").exists():
        raise ValueError(f"{path}: missing checkout")
    if git(path, "config", "--get", "remote.origin.url") != url:
        raise ValueError(f"{path}: expected origin {url}")
    head = git(path, "rev-parse", "HEAD")
    if head != commit:
        raise ValueError(f"{path}: found {head}, expected {commit}")

    # Preserve local work, including commits made directly in submodules.
    if git(path, "status", "--porcelain", "-uno", "--ignore-submodules=untracked"):
        raise ValueError(f"{path}: tracked changes or a changed submodule; inspect git status")
    if not (path / ".gitmodules").is_file():
        return 0
    modules = submodule_status(path)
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
    parser.add_argument("--check", action="store_true", help="verify pins without fetching")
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
        count = check_repo(path, url, commit, tags[0] if tags else None, args.check)
        print(f"OK ({count} submodules)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(str(error))
