"""Identify Git sources and preserve the patches approved for a capture."""

import hashlib
import os
import subprocess

from tt_trace.artifacts import OUTPUT, WORKSPACE

UPSTREAM = OUTPUT / "upstream"
CRANK_ROOT = OUTPUT / "stacks/crank"
ALIGNED_ROOT = OUTPUT / "stacks/aligned"
STACK = ("tt-xla", "tt-mlir", "tt-metal", "ttsim")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(path, *args):
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", path, *args], capture_output=True, check=False
    )
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or f"Git failed in {path}")
    return result.stdout


def repository(path, exclude=()):
    if not (path / ".git").exists():
        raise ValueError(f"No Git checkout at {path}")
    sha, subject = (
        git(path, "log", "-1", "--format=%H%x00%s").decode(errors="replace").rstrip().split("\0", 1)
    )
    branch = git(path, "branch", "--show-current").decode(errors="replace").strip()
    paths = ["--", ".", *exclude]
    status = git(
        path, "status", "--porcelain=v1", "-z", "-uall", "--ignore-submodules=none", *paths
    )
    patch = b""
    changes = {}
    if status:
        patch = git(path, "diff", "--binary", "--no-ext-diff", "--submodule=diff", "HEAD", *paths)
        staged = git(path, "diff", "--cached", "--binary", "--no-ext-diff", *paths)
        untracked = {}
        for raw in git(path, "ls-files", "-oz", "--exclude-standard", *paths).split(b"\0"):
            if raw:
                file = path / os.fsdecode(raw)
                if file.is_symlink():
                    value = hashlib.sha256(os.fsencode(os.readlink(file))).hexdigest()
                elif file.is_file():
                    value = digest(file)
                else:
                    raise ValueError(f"Cannot fingerprint {file}")
                untracked[os.fsdecode(raw)] = value
        changes = {
            "patch_sha256": hashlib.sha256(patch).hexdigest(),
            "index_sha256": hashlib.sha256(staged).hexdigest(),
            "untracked": untracked,
        }
        # A submodule can have untracked inputs invisible in the parent diff.
        for line in status.split(b"\0"):
            if len(line) > 3 and line[2:3] == b" " and line[:2] != b"??":
                child = path / os.fsdecode(line[3:])
                if (child / ".git").exists():
                    changes.setdefault("submodules", {})[os.fsdecode(line[3:])] = repository(child)[
                        0
                    ]
    return {
        "commit": sha,
        "branch": branch or None,
        "subject": subject,
        "dirty": bool(status),
        **changes,
    }, patch


def inspect_sources(tt, output, *, preview=False):
    from . import workspace

    repos, patches = {}, {}
    upstream = {"crank": CRANK_ROOT / "upstream", "aligned": ALIGNED_ROOT / "upstream"}.get(
        tt, UPSTREAM
    )
    sources = ("tt-mlir", "tt-metal") if tt == "crank" else STACK if tt else ()
    if tt == "aligned":
        sources = (*STACK, "sfpi")
    for name in ("workbench", *sources):
        path = WORKSPACE if name == "workbench" else upstream / name
        exclude = []
        if output.resolve().is_relative_to(path):
            base = output.resolve().relative_to(path)
            exclude = [f":(exclude,literal){base / d}" for d in ("single", "suites", "campaigns")]
        try:
            if name == "workbench" and (info := workspace.current()):
                repos[name] = workspace.Store(OUTPUT).inspect(info["snapshot_id"])
            else:
                repos[name], patches[name] = repository(path, exclude)
        except (OSError, ValueError) as exc:
            if not preview:
                raise
            repos[name] = {"error": str(exc)}
    return repos, patches


def dirty_names(repos):
    return [name for name, repo in repos.items() if repo.get("dirty")]


class DirtySources(ValueError):
    """A capture needs explicit per-invocation consent before making any changes."""


def require_clean(repos, allow_dirty):
    dirty = dirty_names(repos)
    if dirty and (not allow_dirty or dirty != ["workbench"]):
        if set(dirty) - {"workbench"}:
            raise DirtySources("Restore clean upstream sources: " + ", ".join(dirty))
        raise DirtySources(
            f"Uncommitted changes in {', '.join(dirty)}. Commit or use --allow-dirty."
        )


def save_patches(folder, patches):
    for name, patch in patches.items():
        if patch:
            (folder / "patches").mkdir(exist_ok=True)
            (folder / f"patches/{name}.patch").write_bytes(patch)
