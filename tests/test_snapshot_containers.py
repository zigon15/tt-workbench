"""Exercise the real launchers with a tiny worker, without starting TT-Sim."""

import os
import shutil
import subprocess

import pytest

from tt_trace.artifacts import WORKSPACE


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


@pytest.mark.parametrize("stack", ["reference", "aligned", "crank"])
def test_snapshot_worker_mounts(tmp_path, stack):
    output = tmp_path / "output"
    source = output / ".tt-runtime/source"
    capture = output / "experiments/single/test"
    cache = output / "cache/kernels/test"
    (capture / "logs").mkdir(parents=True)
    installation = output if stack == "reference" else output / "stacks" / stack
    upstream = installation / "upstream"
    mlir = upstream / "tt-mlir"
    xla = upstream / "tt-xla"
    write(tmp_path / "main/private", "development")
    write(output / "snapshots/private", "archive")
    script = "crank.sh" if stack == "crank" else "stack.sh"
    for name in (
        f"scripts/{script}",
        "scripts/workspace.py",
        "scripts/blackhole-env.sh",
        "packages/tt-trace/src/tt_trace/__init__.py",
        "packages/tt-trace/src/tt_trace/layout.py",
        "revisions.aligned.lock",
    ):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WORKSPACE / name, source / name)
    # A source mount must reject writes even from container root.
    write(
        source / "projects/profiler/src/profiler/worker.py",
        f"""
import os
from pathlib import Path
assert Path.cwd() == Path({str(capture)!r})
assert not Path({str(tmp_path / "main/private")!r}).exists()
assert not Path({str(output / "snapshots/private")!r}).exists()
for root in ({str(source)!r}, {str(mlir)!r}):
    try:
        (Path(root) / 'test-write').touch()
    except PermissionError:
        pass
    except OSError as exc:
        assert exc.errno == 30  # read-only filesystem
    else:
        raise AssertionError(root)
(Path(os.environ["TT_METAL_CACHE"]) / "worker").touch()
Path("finished").touch()
""",
    )
    real = os.environ.get("TEST_SNAPSHOT_PODMAN") == "1"
    tag = "dt-906d92a39a949921327eeb98f01a73fb81c6a6c37beab00ab8a5ea8c9033b228"
    if stack != "aligned" and real:
        repo = "tt-mlir" if stack == "crank" else "tt-xla"
        image = f"ghcr.io/tenstorrent/{repo}/{repo}-ci-ubuntu-24-04"
        tags = subprocess.check_output(
            ["podman", "images", image, "--format", "{{.Tag}}"], text=True
        ).splitlines()
        assert tags, f"Install the {repo} CI image first"
        tag = tags[0]
    write(mlir / ".github/get-docker-tag.sh", f"echo {tag}\n")
    write(xla / ".github/get-docker-tag.sh", f"echo {tag}\n")
    write(xla / "venv/bin/python", '#!/bin/sh\nexec python3 "$@"\n')
    (xla / "venv/bin/python").chmod(0o755)
    write(xla / "venv/activate", 'function uv() { :; }\nexport PATH="$PWD/venv/bin:$PATH"\n')
    write(xla / "build/aligned-requirements.lock", "")
    write(mlir / "env/activate", 'export PATH="$PWD/../tt-xla/venv/bin:$PATH"\n')
    if stack == "crank":
        image_id = (
            subprocess.check_output(
                ["podman", "image", "inspect", "--format", "{{.Id}}", f"{image}:{tag}"], text=True
            ).strip()
            if real
            else "fake"
        )
        write(installation / "image.id", image_id)
    env = {**os.environ, "TT_METAL_CACHE": str(cache), "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("TT_WORKBENCH_IMAGE", None)
    if not real:
        write(tmp_path / "podman", '#!/bin/bash\nprintf "%s\\n" "$@"\n')
        (tmp_path / "podman").chmod(0o755)
        env["PATH"] = f"{tmp_path}:{env['PATH']}"
    args = ["--aligned"] if stack == "aligned" else []
    result = subprocess.run(
        ["bash", source / "scripts" / script, *args, "worker", capture],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    if real:
        assert (capture / "finished").exists() and (cache / "worker").exists()
    else:
        mounts = result.stdout.splitlines()
        assert f"{source}:{source}:ro" in mounts
        assert f"{capture}:{capture}" in mounts
        assert f"{cache}:{cache}" in mounts
        assert f"{output}:{output}" not in mounts
        assert not any(str(tmp_path / "main") in arg for arg in mounts)
