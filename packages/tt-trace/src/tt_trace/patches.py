"""Stable build identities and display names for optional compiler changes."""

import hashlib
import json
import re

# Set IDs are part of the hashed file paths in existing builds and snapshots.
_DISPLAY = {"p2-residual-guard": "residual-guard"}
_IDS = {label: key for key, label in _DISPLAY.items()}
_OLD_CANDIDATES = {"p2-residual-guard", "layout-safety"}
LABELS = {"candidate": "Candidate fix", "performance": "Performance", "precision": "Precision"}
ALIGNED_PROMOTED = frozenset(
    {
        "aligned-batchnorm",
        "aligned-bn-buffers",
        "aligned-scatter",
        "aligned-pool-ties",
        "aligned-conv-reader",
    }
)
ALIGNED_CANDIDATES = ALIGNED_PROMOTED | frozenset(
    {
        "aligned-cnn",  # Saved pre-split suites.
        "aligned-conv-fp32",
        "aligned-conv-blocks",
        "aligned-conv-partials",
        "aligned-batch-mean",
    }
)


def aligned_fixes(root):
    """Read the same ordered, hash-pinned series for bootstrap and the UI."""
    manifest = root / "aligned/series.json"
    if manifest.resolve() != manifest or not manifest.is_file():
        raise ValueError(f"Missing or linked aligned fix manifest: {manifest}")
    entries = json.loads(manifest.read_text(), object_pairs_hook=tuple)
    if not isinstance(entries, tuple) or not entries:
        raise ValueError(f"Expected an ordered object of aligned fixes in {manifest}")
    fixes = {}
    for key, expected in entries:
        match = re.fullmatch(
            r"(aligned/)?(tt-xla|tt-metal|tt-mlir)/(\d{2}-[A-Za-z0-9][A-Za-z0-9._-]*)\.patch",
            key,
        )
        if not match:
            raise ValueError(f"Invalid aligned fix: {key}")
        prefix, repo, stem = match.groups()
        name = f"{repo}/{stem}.patch"
        if name in fixes:
            raise ValueError(f"Duplicate aligned fix: {name}")
        folder = root / (prefix or "") / repo / stem
        patch = folder / f"{stem}.patch"
        readme = folder / "README.md"
        if (
            folder.resolve() != folder
            or not folder.is_dir()
            or set(folder.iterdir()) != {patch, readme}
            or any(p.is_symlink() or not p.is_file() for p in (patch, readme))
            or hashlib.sha256(patch.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"Missing, linked or changed aligned fix: {key}")
        fixes[name] = patch
    return fixes


def patch_id(name):
    return _IDS.get(name, name)


def patch_name(name):
    return _DISPLAY.get(name, name)


def categories(provenance):
    """Offline history must not depend on what is installed in today's library."""
    saved = provenance.get("patch_categories", {})
    names = provenance.get("performance_patches", {}).get("sets", [])
    return {
        name: saved.get(name, "candidate" if patch_id(name) in _OLD_CANDIDATES else "performance")
        for name in names
    }


def patch_label(name, kind):
    return f"{LABELS.get(kind, 'Unknown category')} · {patch_name(name)}"


def selection_label(kinds):
    return " → ".join(patch_label(name, kind) for name, kind in kinds.items())
