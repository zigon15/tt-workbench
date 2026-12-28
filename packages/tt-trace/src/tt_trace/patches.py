"""Stable build identities and display names for optional compiler changes."""

# Set IDs are part of the hashed file paths in existing builds and snapshots.
_DISPLAY = {"p2-residual-guard": "residual-guard"}
_IDS = {label: key for key, label in _DISPLAY.items()}
_OLD_CANDIDATES = {"p2-residual-guard", "layout-safety"}
LABELS = {"candidate": "Candidate fix", "performance": "Performance", "precision": "Precision"}
ALIGNED_CANDIDATES = frozenset(
    {
        "aligned-cnn",  # Saved pre-split suites.
        "aligned-batchnorm",
        "aligned-bn-buffers",
        "aligned-scatter",
        "aligned-conv-fp32",
        "aligned-conv-reader",
        "aligned-conv-blocks",
        "aligned-conv-partials",
        "aligned-pool-ties",
        "aligned-batch-mean",
    }
)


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
