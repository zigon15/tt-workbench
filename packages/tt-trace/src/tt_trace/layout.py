"""Checkout paths shared by the host tools and the pre-install bootstrap."""


def grouped(root):
    marker = root.parent / ".tt-workbench"
    if marker.is_symlink():
        raise ValueError("Linked worktree layout marker")
    return marker.is_file() and root.name in marker.read_text().splitlines()


def output_paths(root):
    """Return the private build area and the shared output directory."""
    if not grouped(root):
        return root / "output", root / "output"
    shared = root.parent / "output"
    private = shared if root.name == "main" else shared / "builds" / root.name
    if private.resolve() != private or shared.resolve() != shared:
        raise ValueError("Linked worktree output directory")
    return private, shared
