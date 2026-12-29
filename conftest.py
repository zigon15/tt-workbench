"""Keep host tests, including detached snapshot subprocesses, off real TT installations."""

import os

import pytest


@pytest.fixture(scope="session")
def blocked_podman(tmp_path_factory):
    directory = tmp_path_factory.mktemp("host-tools")
    command = directory / "podman"
    command.write_text("#!/bin/sh\necho 'Podman disabled for host tests' >&2\nexit 1\n")
    command.chmod(0o755)
    return directory


@pytest.fixture(autouse=True)
def host_only(request, monkeypatch, blocked_podman):
    # Unlike Python mocks, PATH follows the coordinator across exec and background handoff.
    opt_in = {
        "test_ttsim.py": "TEST_TTSIM",
        "test_frontends.py": "TEST_CRANK",
        "test_snapshot_containers.py": "TEST_SNAPSHOT_PODMAN",
    }.get(request.node.path.name)
    if not opt_in or os.getenv(opt_in) != "1":
        monkeypatch.setenv("PATH", str(blocked_podman), prepend=os.pathsep)
