"""Standard fix manifests and stable identities for optional compiler changes."""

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
        "aligned-conv-blocks",
        "aligned-batch-mean",
        "sdpa-precision-config",
        "conv-padding-queries",
        "reduce-height-ownership",
        "matmul-transpose-shards",
        "conv-transpose-weight-dtype",
        "conv-transpose-shard-consistency",
        "matmul-reuse-transpose-a",
        "matmul-reuse-transpose-b",
        "matmul-mcast-transpose-b",
        "aligned-matmul-tiles",
        "aligned-sharded-readback",
        "aligned-conv-halo",
        "aligned-sliced-packing",
        "crank-cast-truncation",
        "crank-scalar-results",
        "crank-spatial-index",
        "crank-pool-indices",
        "crank-conv-backward",
        "crank-erf",
        "crank-bf16-roundtrip",
        "crank-batch-norm",
        "crank-scatter-row",
        "crank-mock-mesh",
        "crank-transpose-compute",
    }
)


def _unique_entries(pairs):
    entries = dict(pairs)
    if len(entries) != len(pairs):
        raise ValueError("Duplicate standard fix or series")
    return entries


def _fix_files(root):
    """Index physical files by repository and filename, independent of set order."""
    files = {}
    for folder in root.iterdir():
        if folder.name == "__pycache__":
            continue
        if folder.is_file() and (folder.suffix == ".md" or folder.name == "series.json"):
            continue
        if (
            folder.is_symlink()
            or not folder.is_dir()
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", folder.name)
        ):
            raise ValueError(f"Invalid or linked standard fix directory: {folder}")
        guide = folder / "README.md"
        if guide.is_symlink() or not guide.is_file():
            raise ValueError(f"Missing or linked standard fix guide: {guide}")
        previous = len(files)
        for repo in folder.iterdir():
            if repo == guide:
                continue
            if (
                repo.name not in {"tt-metal", "tt-mlir", "tt-xla"}
                or repo.is_symlink()
                or not repo.is_dir()
            ):
                raise ValueError(f"Invalid or linked standard fix repository: {repo}")
            for path in repo.iterdir():
                if path.is_symlink():
                    raise ValueError(f"Linked standard fix file: {path}")
                if path.name == "tests" and path.is_dir():
                    continue
                key = f"{repo.name}/{path.name}"
                if key in files:
                    raise ValueError(f"Duplicate standard fix file: {key}")
                if path.suffix != ".patch" or not path.is_file():
                    raise ValueError(f"Expected only registered patches and tests in {repo}")
                files[key] = path
        if len(files) == previous:
            raise ValueError(f"Empty standard fix directory: {folder}")
    return files


def fix_library(root):
    """Resolve ordered IDs to verified files for bootstrap, the CLI and Explorer."""
    manifest = root / "series.json"
    if manifest.resolve() != manifest or not manifest.is_file():
        raise ValueError(f"Missing or linked standard fix manifest: {manifest}")
    series = json.loads(manifest.read_text(), object_pairs_hook=_unique_entries)
    if not isinstance(series, dict) or not series:
        raise ValueError(f"Expected an ordered fix series in {manifest}")

    library = {}
    files = _fix_files(root)
    for key, expected in series.items():
        if not re.fullmatch(
            r"(tt-xla|tt-metal|tt-mlir)/\d{2}-[A-Za-z0-9][A-Za-z0-9._-]*\.patch", key
        ):
            raise ValueError(f"Invalid standard fix: {key}")
        patch = files.get(key)
        if not patch or hashlib.sha256(patch.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing, linked or changed standard fix: {key}")
        library[key] = patch
    if unused := files.keys() - series.keys():
        raise ValueError(f"Expected only registered patches; unregistered fix: {min(unused)}")
    return library


def aligned_fixes(root):
    return fix_library(root)


CRANK_REPOS = ("tt-mlir", "tt-metal")


def backend_fixes(aligned):
    """Share the aligned backend in manifest order, excluding frontend adapters."""
    return {key: path for key, path in aligned.items() if key.split("/")[0] in CRANK_REPOS}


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
