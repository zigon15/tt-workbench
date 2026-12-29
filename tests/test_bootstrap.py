"""Exercise the bootstrap CLI against small local checkouts, without a network."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()


def bootstrap(root, *, check=False, error=None):
    args = [sys.executable, "-B", "scripts/bootstrap.py"]
    if check:
        args.append("--check")
    result = subprocess.run(args, cwd=root, text=True, capture_output=True, check=False)
    if error:
        assert result.returncode != 0
        assert error in result.stderr
    else:
        assert result.returncode == 0, result.stderr
    return result.stdout


def edit(before, after):
    return f"--- a/input\n+++ b/input\n@@ -1 +1 @@\n-{before}\n+{after}\n"


def add_fix(patches, name, data):
    folder = patches / name
    folder.mkdir()
    (folder / "README.md").write_text(f"# {name}\n")
    (folder / f"{name}.patch").write_text(data)


@pytest.fixture
def workspace(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("bootstrap.py", "workspace.py"):
        shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / name, scripts / name)
    layout = Path("packages/tt-trace/src/tt_trace/layout.py")
    (tmp_path / layout.parent).mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / layout, tmp_path / layout)
    repo = tmp_path / "output/upstream/pytorch/xla"
    repo.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    git(repo, "remote", "add", "origin", "https://github.com/example/pytorch-xla.git")
    git(repo, "config", "user.name", "Example")
    git(repo, "config", "user.email", "example@example.org")
    (repo / "input").write_text("base\n")
    git(repo, "add", "input")
    git(repo, "commit", "-qm", "pin")
    pin = git(repo, "rev-parse", "HEAD")
    (tmp_path / "revisions.lock").write_text(f"pytorch/xla example/pytorch-xla {pin}\n")
    patches = tmp_path / "patches/fixes/pytorch-xla"
    patches.mkdir(parents=True)
    (patches / "README.md").write_text("# Fixes\n")
    add_fix(patches, "02-second", edit("middle", "final"))
    add_fix(patches, "01-first", edit("base", "middle"))
    return tmp_path, repo, patches, pin


def test_fresh_shallow_checkout(workspace, monkeypatch):
    root, repo, _, pin = workspace
    remote = root / "remote"
    repo.rename(remote)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{remote.as_uri()}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "https://github.com/example/pytorch-xla.git")
    bootstrap(root, check=True, error="missing checkout")
    assert not repo.exists()
    bootstrap(root)
    assert git(repo, "rev-parse", "--is-shallow-repository") == "true"
    assert git(repo, "rev-list", "--first-parent", "--max-parents=0", "HEAD") == pin
    assert (repo / "input").read_text() == "final\n"
    bootstrap(root, check=True)


def test_patches_are_ordered_clean_and_repeatable(workspace):
    root, repo, patches, pin = workspace
    before = set((repo / ".git/objects").rglob("*"))
    bootstrap(root, check=True, error="fixes missing")
    assert set((repo / ".git/objects").rglob("*")) == before
    assert git(repo, "rev-parse", "HEAD") == pin
    assert (repo / "input").read_text() == "base\n"
    assert "fixes: 2" in bootstrap(root)
    patched = git(repo, "rev-parse", "HEAD")
    assert git(repo, "rev-parse", "HEAD^") == git(repo, "rev-parse", "main") == pin
    assert git(repo, "branch", "--show-current") == ""
    assert (repo / "input").read_text() == "final\n"
    bootstrap(root, check=True)
    bootstrap(root)
    assert git(repo, "status", "--porcelain") == ""
    assert git(repo, "rev-parse", "HEAD") == patched
    (patches / "02-second/README.md").write_text("# Updated evidence\n")
    bootstrap(root, check=True)
    assert git(repo, "rev-parse", "HEAD") == patched
    (patches / "02-second/02-second.patch").write_text(edit("middle", "new"))
    bootstrap(root, check=True, error="out of date")
    assert (repo / "input").read_text() == "final\n"
    bootstrap(root)
    assert (repo / "input").read_text() == "new\n"
    assert git(repo, "rev-parse", "HEAD^") == pin
    (patches / "02-second/02-second.patch").write_text(edit("middle", "final"))
    bootstrap(root)
    assert git(repo, "rev-parse", "HEAD") == patched


def test_failure_leaves_no_partial_series(workspace):
    root, repo, patches, pin = workspace
    (patches / "02-second/02-second.patch").write_text(edit("wrong", "bad"))
    bootstrap(root, error="02-second.patch")
    assert git(repo, "rev-parse", "HEAD") == pin
    assert (repo / "input").read_text() == "base\n"
    assert git(repo, "status", "--porcelain") == ""


@pytest.mark.parametrize("category", ["performance", "candidates", "precision"])
def test_only_fixes_are_applied_even_when_optional_patch_matches(workspace, category):
    root, repo, _, _ = workspace
    optional = root / "patches" / category / "test/pytorch-xla"
    optional.mkdir(parents=True)
    (optional / "01-opt-in.patch").write_text(edit("final", "experimental"))
    assert "fixes: 2" in bootstrap(root)
    assert (repo / "input").read_text() == "final\n"
    bootstrap(root, check=True)
    (optional / "01-opt-in.patch").write_text("invalid diff")
    bootstrap(root, check=True)


def test_migration_preserves_existing_patched_tree_and_commit(workspace):
    root, repo, patches, _ = workspace
    for patch in sorted(patches.glob("*/*.patch")):
        git(repo, "apply", str(patch))
    git(repo, "commit", "-qam", "previously installed fixes")
    before = git(repo, "rev-parse", "HEAD", "HEAD^{tree}")
    bootstrap(root, check=True)
    bootstrap(root)
    assert git(repo, "rev-parse", "HEAD", "HEAD^{tree}") == before
    assert git(repo, "branch", "--show-current") == "main"


@pytest.mark.parametrize("name", ["01-duplicate", "04-gap", "oops"])
def test_reject_misnumbered_fixes(workspace, name):
    root, repo, patches, pin = workspace
    add_fix(patches, name, edit("final", "third"))
    bootstrap(root, error="Expected a regular")
    assert git(repo, "rev-parse", "HEAD") == pin


@pytest.mark.parametrize("invalid", ["flat", "extra", "mismatch", "missing", "link", "linked_dir"])
def test_reject_malformed_fix_before_application(workspace, invalid):
    root, repo, patches, pin = workspace
    folder = patches / "02-second"
    patch = folder / "02-second.patch"
    if invalid == "flat":
        patch.rename(patches / patch.name)
        shutil.rmtree(folder)
    elif invalid == "extra":
        (folder / "other.patch").write_text(edit("final", "extra"))
    elif invalid == "mismatch":
        patch.rename(folder / "02-other.patch")
    elif invalid == "missing":
        (folder / "README.md").unlink()
    else:
        target = folder if invalid == "linked_dir" else patch
        target.rename(root / "external")
        target.symlink_to(root / "external")
    bootstrap(root, error="legacy fix" if invalid == "flat" else "Expected")
    assert git(repo, "rev-parse", "HEAD") == pin


def test_missing_directory_and_legacy_paths_are_not_silently_skipped(workspace):
    root, repo, patches, pin = workspace
    patches.rename(root / "patches/pytorch-xla")
    bootstrap(root, error="legacy fixes")
    patches.parent.rmdir()
    bootstrap(root, check=True, error="correctness fix directory")
    assert git(repo, "rev-parse", "HEAD") == pin


def test_preserve_local_edits_and_branches(workspace):
    root, repo, patches, _ = workspace
    (repo / "input").write_text("user\n")
    bootstrap(root, error="tracked changes")
    assert (repo / "input").read_text() == "user\n"
    git(repo, "commit", "-qam", "user")
    bootstrap(root, error="local commits differ")
    (repo / "input").write_text("final\n")
    git(repo, "commit", "-qam", "equivalent fixes")
    head = git(repo, "rev-parse", "HEAD")
    bootstrap(root)
    bootstrap(root, check=True)
    assert git(repo, "branch", "--show-current") == "main"
    assert git(repo, "rev-parse", "HEAD") == head
    (patches / "02-second/02-second.patch").write_text(edit("middle", "new"))
    bootstrap(root, error="local commits differ")
    assert git(repo, "rev-parse", "HEAD") == head


def test_patches_do_not_overwrite_untracked_files(workspace):
    root, repo, patches, pin = workspace
    (repo / ".git/info/exclude").write_text("local\n")
    (repo / "local").write_text("keep\n")
    add_fix(patches, "03-add", "--- /dev/null\n+++ b/local\n@@ -0,0 +1 @@\n+new\n")
    bootstrap(root, error="local")
    assert git(repo, "rev-parse", "HEAD") == pin
    assert (repo / "local").read_text() == "keep\n"
    assert (repo / "input").read_text() == "base\n"


def test_unpatched_repositories_still_require_the_pin(workspace):
    root, repo, patches, pin = workspace
    shutil.rmtree(patches)
    bootstrap(root)
    bootstrap(root, check=True)
    assert git(repo, "rev-parse", "HEAD") == pin
    git(repo, "commit", "--allow-empty", "-qm", "different commit")
    bootstrap(root, error=f"expected {pin}")
