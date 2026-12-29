"""Checkout paths shared by the host tools and the pre-install bootstrap."""


def grouped(root):
    marker = root.parent / ".tt-workbench"
    if marker.is_symlink():
        raise ValueError("Linked worktree layout marker")
    return marker.is_file() and root.name in marker.read_text().splitlines()


def candidate(root):
    return root.name == "candidate" and grouped(root)


def managed_default(root):
    return grouped(root) and not candidate(root) and (root / ".git").exists()


def run_store(root):
    return "experiments" if candidate(root) else "runs"


def read_stores(output):
    """Pair only registered group stores. Writes always use the requested store."""
    root = output.resolve()
    other = {"runs": "experiments", "experiments": "runs"}.get(root.name)
    if other and root.parent.name == "output" and grouped(root.parents[1] / "candidate"):
        peer = root.with_name(other)
        if peer.is_symlink():
            raise ValueError(f"Linked run store: {peer}")
        return root, peer
    return (root,)


def output_paths(root):
    """Return the private build area and the shared output directory."""
    if not grouped(root):
        return root / "output", root / "output"
    shared = root.parent / "output"
    private = shared if root.name == "main" else shared / "builds" / root.name
    if private.resolve() != private or shared.resolve() != shared:
        raise ValueError("Linked worktree output directory")
    return private, shared
