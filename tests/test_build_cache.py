"""Retention can only discard regenerable products of a verified build."""

import os

import pytest

from profiler import build, build_cache, patches
from profiler.cli import main
from tt_trace.artifacts import load, save
from tt_trace.ranking import fingerprint


@pytest.fixture
def stack(tmp_path, monkeypatch):
    cache = tmp_path / "cache/performance"
    monkeypatch.setattr(patches, "CACHE", cache)
    monkeypatch.setattr(build, "WORKSPACE", tmp_path)
    monkeypatch.setattr(build, "BUILD_RECORD", tmp_path / "build/profile-stack.json")
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "library/performance")
    patch = patches.PATCHES / "demo/tt-xla/01-test.patch"
    patch.parent.mkdir(parents=True)
    patch.write_text("--- a/source\n+++ b/source\n@@ -1 +1 @@\n-base\n+patched\n")
    suite = tmp_path / "suites/saved"
    selection = {"patches": ["demo"]}
    kinds = {}
    info = patches.archive(selection, tmp_path, suite, kinds=kinds)
    sources, trees = {}, {}
    for name in patches.STACK:
        repo = tmp_path / "upstream" / name
        repo.mkdir(parents=True)
        patches.git(repo, "init", "-q")
        (repo / ".gitignore").write_text("/build/\n")
        (repo / "source").write_text("base\n")
        patches.git(repo, "add", ".")
        patches.git(
            repo,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "base",
        )
        sources[name] = {"commit": patches.git(repo, "rev-parse", "HEAD"), "dirty": False}
        if name == "tt-xla":
            patches.git(repo, "apply", "--index", str(patch))
            (repo / "build").mkdir()
            (repo / "build/product").write_bytes(b"code")
        trees[name] = patches.git(repo, "write-tree")
    base = {"sources": sources}
    key = patches.fingerprint({"inputs": base, "patches": info["sha256"]})
    folder = cache / key
    (folder / "build").mkdir(parents=True)
    (tmp_path / "upstream").rename(folder / "upstream")
    record = {
        "performance_stack": key,
        "inputs": {**base, "patched_trees": trees, "performance_patches": info},
    }
    save(folder / "build/profile-stack.json", record)
    save(
        suite / "suite.json",
        {
            "suite_id": suite.name,
            "status": "completed",
            "provenance": {
                "performance_stack": key,
                "build_id": patches.fingerprint(record),
                "performance_patches": info,
                "patch_categories": kinds,
            },
        },
    )
    for marker in (folder / "build/profile-stack.json", suite / "suite.json"):
        os.utime(marker, (1, 1))
    return folder


def test_preview_trim_and_policy(stack, tmp_path, capsys):
    args = ["--output", str(tmp_path), "cache", "--local"]
    assert main([*args, "--json"]) == 0
    assert "eligible" in capsys.readouterr().out
    assert stack.exists()
    assert main([*args, "--auto-days", "7"]) == 1
    assert main([*args, "--auto-days", "7", "--yes"]) == 0
    notify = []
    current = load(stack / "build/profile-stack.json")["inputs"]["performance_patches"]["sha256"]
    build_cache.automatic(stack.parent, tmp_path, current, notify.append)
    build_cache.automatic(stack.parent, tmp_path / "other", "different", notify.append)
    assert stack.exists()
    build_cache.automatic(stack.parent, tmp_path, "different", notify.append)
    assert not stack.exists()
    retained = next((tmp_path / "cache/retained").iterdir())
    assert not (retained / "upstream/tt-xla/build").exists()
    assert (retained / "build/profile-stack.json").exists()
    assert (retained / "upstream/tt-xla/source").read_text() == "patched\n"
    assert (retained / "upstream/tt-xla/.git").is_dir()
    assert main([*args, "--auto-days", "0", "--yes"]) == 0
    assert not (tmp_path / "cache/retention.json").exists()


@pytest.mark.parametrize(
    "case", ["paused", "running", "report", "corrupt", "dirty", "link", "recent", "missing"]
)
def test_protected_or_unverified_stack_is_never_trimmed(stack, tmp_path, case):
    marker = tmp_path / "suites/saved/suite.json"
    suite = load(marker)
    repo = stack / "upstream/tt-xla"
    if case == "paused":
        folder = tmp_path / "campaigns/paused"
        folder.mkdir(parents=True)
        save(folder / "configuration.json", {})
        save(
            folder / "campaign.json",
            {
                "version": 1,
                "id": folder.name,
                "status": "paused",
                "configuration_sha256": fingerprint({}),
                "stages": [{"patch": suite["provenance"]["performance_patches"]["sha256"]}],
            },
        )
    elif case in ("running", "report"):
        suite["status"] = "running" if case == "running" else "failed"
        suite["models"] = {"x": {"report_pending": case == "report"}}
        save(marker, suite)
        os.utime(marker, (1, 1))
    elif case == "corrupt":
        next(marker.parent.rglob("*.patch")).write_text("changed")
    elif case == "dirty":
        (repo / "source").write_text("local edits")
    elif case == "link":
        (repo / "build").rename(tmp_path / "outside")
        (repo / "build").symlink_to(tmp_path / "outside")
    elif case == "recent":
        marker.touch()
    elif case == "missing":
        marker.unlink()
    (row,) = build_cache.retain(stack.parent, tmp_path, 7, apply=True)
    assert row["action"] == "keep" and row["reason"]
    assert (repo / "build/product").read_bytes() == b"code"
