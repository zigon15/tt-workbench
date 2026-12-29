"""Verify Crank's build receipt without a compiler, network or simulator."""

import subprocess
import sys

import pytest

from profiler import build, crank_stack, patches
from profiler.api import resolve_job
from profiler.provenance import digest
from tt_trace.artifacts import WORKSPACE, load, save
from tt_trace.patches import ALIGNED_PROMOTED, aligned_fixes

PROMOTED = [
    "crank-cast-truncation",
    "crank-scalar-results",
    "crank-spatial-index",
    "crank-pool-indices",
    "crank-conv-backward",
    "crank-erf",
]


def test_compiled_crank_candidates(tmp_path):
    preset = load(WORKSPACE / "benchmarks/presets/crank-lowerings.json")
    names = ["crank-bf16-roundtrip", "crank-batch-norm"]
    control = resolve_job(preset, tmp_path)
    assert control.suite["workers"] == 1 and not control.suite.get("performance_patches")
    assert len(control.profiles) == 5
    for p in control.profiles:
        assert (p.frontend, p.execution, p.backward) == ("crank", "compiled", "native")
        assert p.steps == 1 and p.seed == 7 and p.precision == "bfloat16"
        assert not p.warmup and not p.device_timing and not p.noc
    job = resolve_job({**preset, "patches": names}, tmp_path)
    assert job.profiles == control.profiles
    for name in PROMOTED:
        assert name in ALIGNED_PROMOTED
        assert not (WORKSPACE / "patches/candidates" / name).exists()
        with pytest.raises(ValueError, match="standard aligned"):
            resolve_job({**preset, "patches": [name]}, tmp_path)
    kinds = {}
    info, files = patches.read_series(job.suite, tmp_path, kinds=kinds)
    assert info["sets"] == names
    assert kinds == dict.fromkeys(names, "candidate")
    assert len(files) == len(names)
    for path, data in files.items():
        assert path.split("/")[1] == "tt-mlir"
        if path.startswith("crank-bf16-roundtrip/"):
            assert (
                data
                == (WORKSPACE / "patches/fixes/bf16-roundtrip" / path.split("/", 1)[1]).read_bytes()
            )
            assert b"preserve_bf16_roundtrip.mlir" in data
        else:
            assert b"diff --git a/tt-crank/tests/python/" in data
    repo = crank_stack.CRANK_ROOT / "upstream/tt-mlir"
    if (repo / ".git").is_dir():
        head = patches.git(repo, "rev-parse", "HEAD")
        paths = [WORKSPACE / "patches/candidates" / key for key in files]
        for path in paths:
            patches.check_series(repo, head, [path])
        patches.check_series(repo, head, paths)


def test_crank_promotion_preserves_archived_order(tmp_path, monkeypatch):
    # Recreate the exact eight-set manifest of 1e63fb2b and 8434e53a.
    folder = tmp_path / "suites/original"
    names = PROMOTED.copy()
    names.insert(2, "crank-bf16-roundtrip")
    names.insert(5, "crank-batch-norm")
    entries = []
    for name in names:
        category = "fixes" if name in PROMOTED else "candidates"
        (source,) = (WORKSPACE / "patches" / category / name / "tt-mlir").glob("*.patch")
        relative = f"{name}/tt-mlir/{source.name}"
        target = folder / "patches/candidates" / relative
        target.parent.mkdir(parents=True)
        target.write_bytes(source.read_bytes())
        entries.append({"path": relative, "sha256": digest(target)})
    sha = "3afb7d68716543820f7eddeaf69b51cca59f9c61c8d0db9b57e357fc07e1992f"
    info = {"sets": names, "files": entries, "sha256": sha}
    provenance = {
        "performance_patches": info,
        "patch_categories": dict.fromkeys(names, "candidate"),
    }
    save(folder / "suite.json", {"suite_id": "original", "provenance": provenance})
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "empty/performance")
    preset = load(WORKSPACE / "benchmarks/presets/crank-lowerings.json")
    saved = {**preset, "patches": names, "patch_snapshot": {"suite": "original", "sha256": sha}}
    job = resolve_job(saved, tmp_path)
    assert patches.read_series(job.suite, tmp_path)[0] == info


def test_crank_promotion_reproduces_validated_trees(monkeypatch):
    repo = crank_stack.CRANK_ROOT / "upstream/tt-mlir"
    if not (repo / ".git").is_dir():
        pytest.skip("requires the pinned TT-MLIR source")
    monkeypatch.syspath_prepend(str(WORKSPACE / "scripts"))
    import bootstrap

    pin = next(row[2] for row in bootstrap.aligned_entries() if row[0] == "tt-mlir")
    fixes = aligned_fixes(WORKSPACE / "patches/fixes")
    series = [path for key, path in fixes.items() if key.startswith("tt-mlir/")]
    assert [p.parent.parent.name for p in series[-6:]] == PROMOTED
    candidate = WORKSPACE / "patches/candidates"
    bn = candidate / "crank-batch-norm/tt-mlir/01-training.patch"
    guard = candidate / "crank-bf16-roundtrip/tt-mlir/06-bf16-roundtrip.patch"
    assert bootstrap.patched_tree(repo, pin, [*series, bn], True) == (
        "2d881d0a1ad9d8177fdcec9afedd6868a3ed1be8"
    )
    assert bootstrap.patched_tree(repo, pin, [*series, guard, bn], True) == (
        "efe40b0a8d1885a2d2b602b98b34e69713453445"
    )


def test_private_crank_copy_and_replay(tmp_path, monkeypatch):
    root = tmp_path / "crank"
    for module in (build, patches, crank_stack):
        monkeypatch.setattr(module, "CRANK_ROOT", root)
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "patches/performance")
    (root / "venv").mkdir(parents=True)
    (root / "image.id").write_text("image")
    (root / "requirements.lock").write_text("requirements")
    sources = {}
    for name in ("tt-mlir", "tt-metal"):
        repo = root / "upstream" / name
        repo.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", repo], check=True)
        (repo / "file").write_text("base\n")
        patches.git(repo, "add", "file")
        patches.git(
            repo,
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "base",
        )
        sources[name] = {
            "commit": patches.git(repo, "rev-parse", "HEAD"),
            "tree": patches.git(repo, "rev-parse", "HEAD^{tree}"),
        }
    patch = tmp_path / "case.patch"
    patch.write_text("--- a/file\n+++ b/file\n@@ -1 +1 @@\n-base\n+patched\n")
    patches.import_patch("crank-test", "tt-mlir", patch, kind="candidate")
    profile = {"version": 1, "backend": "ttsim", "frontend": "crank", "experiment": "tiny_mlp"}
    request = {"version": 1, "patches": ["crank-test"], "profiles": [profile]}
    suite = resolve_job(request, tmp_path).suite
    with pytest.raises(ValueError, match="frontend crank"):
        resolve_job({**request, "profiles": [{**profile, "frontend": "xla"}]}, tmp_path)
    with pytest.raises(ValueError, match="crank-"):
        resolve_job({**request, "patches": ["other"]}, tmp_path)
    with pytest.raises(ValueError, match="tt-mlir or tt-metal"):
        patches.import_patch("crank-invalid", "tt-xla", patch, kind="candidate")
    run = tmp_path / "suites/trial"
    (run / "logs").mkdir(parents=True)
    kinds = {}
    info = patches.archive(suite, tmp_path, run, kinds=kinds)
    save(
        run / "suite.json",
        {
            "suite_id": "trial",
            "provenance": {"performance_patches": info, "patch_categories": kinds},
        },
    )
    saved = {**request, "patch_snapshot": {"suite": "trial", "sha256": info["sha256"]}}
    monkeypatch.setattr(patches, "PATCHES", tmp_path / "missing/performance")
    assert resolve_job(saved, tmp_path).suite["patch_snapshot"] == saved["patch_snapshot"]
    standard = {
        "runtime": "crank",
        "sources": sources,
        "image": "image",
        "requirements": digest(root / "requirements.lock"),
        "standard_fixes": [],
    }
    monkeypatch.setattr(crank_stack, "crank_build", lambda repos: standard)
    monkeypatch.setattr(build, "prepare_tracy", lambda *a, **kw: None)
    commands = []
    monkeypatch.setattr(build, "run_stage", lambda folder, command, *a: commands.append(command))
    monkeypatch.setattr(crank_stack, "artifacts", lambda path: {"lib": "sha"})

    def prepare():
        return build.prepare_crank(run, {}, lambda _: None, lambda: False, info)[0]

    provenance = prepare()
    copy = build.stack_root(provenance)
    assert copy.parent == root / "cache/performance"
    assert (copy / "upstream/tt-mlir/file").read_text() == "patched\n"
    assert (root / "upstream/tt-mlir/file").read_text() == "base\n"
    assert provenance["patched_trees"]["tt-mlir"] != sources["tt-mlir"]["tree"]
    assert prepare() == provenance
    assert [cmd[2:5] for cmd in commands] == [
        ["--performance-stack", copy, action] for action in ("refresh", "check", "check")
    ]
    assert build.stack_command(copy, "worker", run)[2:] == [
        "--performance-stack",
        copy,
        "worker",
        run,
    ]
    monkeypatch.setattr(crank_stack, "artifacts", lambda path: {"lib": "changed"})
    with pytest.raises(ValueError, match="artifacts changed"):
        prepare()
    (copy / "upstream/tt-mlir/file").write_text("dirty\n")
    with pytest.raises(ValueError, match="sources changed"):
        prepare()


def test_receipt_tracks_compiler_and_patch_identity(tmp_path, monkeypatch):
    record = tmp_path / "build/profile-stack.json"
    monkeypatch.setattr(crank_stack, "RECORD", record)
    sources = {name: {"commit": name, "tree": "tree"} for name in ("tt-mlir", "tt-metal")}
    repos = {name: {"commit": name, "dirty": False} for name in sources}
    identity = {
        "sources": sources,
        "artifacts": {"libTTMLIRCompiler.so": "original"},
        "standard_fixes": [{"path": "first", "sha256": "a"}, {"path": "second", "sha256": "b"}],
    }
    monkeypatch.setattr(crank_stack, "build_record", lambda: identity)
    with pytest.raises(ValueError, match="Missing verified"):
        crank_stack.crank_build(repos)
    assert crank_stack.install_crank([sys.executable, "-c", "pass"]) == 0
    assert load(record) == crank_stack.crank_build(repos) == identity
    for field, value in (("dirty", True), ("commit", "different")):
        with pytest.raises(ValueError, match="sources changed"):
            crank_stack.crank_build({**repos, "tt-mlir": {**repos["tt-mlir"], field: value}})
    identity["standard_fixes"].reverse()
    with pytest.raises(ValueError, match="artifacts changed"):
        crank_stack.crank_build(repos)
    identity["standard_fixes"].reverse()
    identity["artifacts"]["libTTMLIRCompiler.so"] = "replaced"
    with pytest.raises(ValueError, match="artifacts changed"):
        crank_stack.crank_build(repos)
    assert crank_stack.install_crank([sys.executable, "-c", "raise SystemExit(1)"]) == 1
    assert not record.exists()


def test_source_check_failure_is_fatal(monkeypatch, tmp_path):
    monkeypatch.setattr(crank_stack, "WORKSPACE", tmp_path)
    with pytest.raises(ValueError, match="TT-Crank source verification failed"):
        crank_stack.source_identity()
