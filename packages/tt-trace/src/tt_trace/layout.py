"""Paths shared by the launcher, frozen coordinator and Podman workers."""

from pathlib import Path


def xla_root(output):
    """Keep installed Ninja and venv paths intact. Fresh installations use xla."""
    stacks = output / "stacks"
    root = stacks / "xla"
    installed = stacks / "aligned"
    if not root.exists() and (installed / "upstream").is_dir():
        root = installed
    if root.resolve() != root:
        raise ValueError("Linked TT-XLA installation")
    return root


def grouped(root):
    marker = root.parent / ".tt-workbench"
    if marker.is_symlink():
        raise ValueError("Linked worktree layout marker")
    return marker.is_file() and root.name in marker.read_text().splitlines()


def frozen(root):
    return root.name == "source" and root.parent.name == ".tt-runtime"


def managed_default(root):
    return (root / ".git").exists()


def run_store(root):
    return "runs"


def read_stores(output):
    """Pair only registered group stores. Writes always use the requested store."""
    root = output.resolve()
    other = {"runs": "experiments", "experiments": "runs"}.get(root.name)
    if (
        other
        and root.parent.name == "output"
        and (grouped(root.parents[1] / "main") or (root.parents[1] / "revisions.lock").is_file())
    ):
        peer = root.with_name(other)
        if peer.is_symlink():
            raise ValueError(f"Linked run store: {peer}")
        return root, peer
    return (root,)


def output_paths(root):
    """Keep existing installations in place; the TT lock owns writes across checkouts."""
    if frozen(root):
        shared = root.parents[1]
    else:
        shared = (root.parent if grouped(root) else root) / "output"
    if shared.resolve() != Path(shared).absolute():
        raise ValueError("Linked worktree output directory")
    return shared, shared
