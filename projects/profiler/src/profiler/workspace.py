"""Freeze a job before queueing and lease the pinned interpreter to its coordinator."""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from tt_trace.artifacts import DEFAULT_RUNS, SHARED_OUTPUT, WORKSPACE, load, resolve_suite
from tt_trace.history import purpose_id
from tt_trace.layout import managed_default, output_paths

from .provenance import digest, git
from .snapshots import Store, fingerprint, safe_directory

LEASE = "TT_PROFILE_WORKSPACE_LEASE"
PROTOCOL = 2
_session = None


def options(parser):
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--isolated", action="store_true", help="execute from a frozen snapshot")
    location.add_argument("--local", action="store_true", help="local CPU development or preview")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--revision", help="freeze a trusted committed revision (default clean HEAD)"
    )
    source.add_argument("--snapshot", help="use a trusted saved snapshot ID")
    parser.add_argument(
        "--experiment",
        dest="experimental",
        action="store_true",
        help="use the experiments store, including for unpatched controls",
    )


def isolated_default():
    return managed_default(WORKSPACE)


def current():
    return _session["info"] if _session else None


def origin():
    return _session.get("branch") if _session else None


def label(info):
    if key := info.get("snapshot_id"):
        return f"Snapshot {key} · {info['commit']}" + (" + local edits" if info["dirty"] else "")
    return f"Legacy worktree · {info['commit']}"


def destination(output, *, managed=False):
    if info := current():
        source = label(info)
    else:
        revision = rev_parse(WORKSPACE, "HEAD") if (WORKSPACE / ".git").exists() else "unknown"
        source = f"{'Snapshot' if managed else WORKSPACE.name} @ {revision}"
    return f"{source} → {output.resolve()}"


def store_for(output, experimental, *, explicit=False):
    output = output.absolute()
    if output.is_symlink():
        raise ValueError(f"Linked run store: {output}")
    if experimental and output.resolve() == (SHARED_OUTPUT / "runs").resolve():
        if explicit:
            raise ValueError("Experiments cannot be written to the official runs store")
        output = SHARED_OUTPUT / "experiments"
    if output.is_symlink():
        raise ValueError(f"Linked run store: {output}")
    return output.resolve()


def candidate_selection(data):
    from .patches import local_set

    for name in data.get("performance_patches") or data.get("patches") or ():
        try:
            if local_set(name)[0] == "candidate":
                return True
        except ValueError:
            continue  # Archived sets are resolved by the saved patch manifest.
    return False


def selected_store(output, suites):
    if not _session:
        return output
    from .patches import read_series

    def candidate(data):
        if not data.get("patch_snapshot"):
            return candidate_selection(data)
        kinds = {}
        read_series(data, output, kinds=kinds)
        return "candidate" in kinds.values()

    if any(candidate(data) for data in suites):
        output = store_for(output, True, explicit=_session["explicit"])
        # A campaign can select candidates in a nested preset. Its background
        # coordinator must inherit the final store, including on its first launch.
        _session["store"] = str(output)
    return output


def use_managed(args):
    if current() or not hasattr(args, "isolated"):
        return False
    if args.revision or args.snapshot or args.isolated or args.command == "regressions":
        if args.local:
            raise ValueError("Cannot select a snapshot with --local")
        return True
    if not isolated_default():
        return False
    if args.command in ("benchmark", "campaign", "smoke", "cache", "build"):
        if args.command == "build" and args.target in ("viewer", "packages"):
            return False
        if args.local and (getattr(args, "action", None) == "validate" or args.command == "cache"):
            return False
        return not (args.local and args.command == "campaign")
    if args.command in ("run", "suite"):
        if (
            args.experimental
            or args.purpose == "candidate"
            or getattr(args, "performance_patches", None)
        ):
            return True
        if args.command == "suite" and (args.rerun or args.retry or args.confirm):
            path = resolve_suite(args.output, args.rerun or args.retry or args.confirm)
            if load(path / "suite.json").get("provenance", {}).get("isolation") or args.confirm:
                return True
            config = load(path / "configuration.json")
        elif args.backend:
            return args.backend == "ttsim"
        elif args.config:
            if str(args.config) == "-":
                args.stdin_json = sys.stdin.read()
                config = json.loads(args.stdin_json)
            else:
                config = load(args.config)
            if not isinstance(config, dict):
                raise ValueError("Expected a JSON object in --config")
        else:
            return False
        return any(
            isinstance(row, dict) and row.get("backend") == "ttsim"
            for row in config.get("profiles", [config])
        )
    return False


def add_commands(subs):
    p = subs.add_parser("workspace", help="prepare or inspect the snapshot runtime")
    p.add_argument("action", choices=("init", "status", "list", "verify"))
    p.add_argument("--revision", help="trusted commit to prepare with init")
    p.add_argument("--bootstrap", action="store_true", help="bootstrap TT-XLA with init")
    p.add_argument("--json", action="store_true")
    p = subs.add_parser("snapshot", help="inspect trusted source archives or prune unused previews")
    p.add_argument("action", choices=("list", "show", "verify", "clean"))
    p.add_argument("id", nargs="?")
    p.add_argument("--json", action="store_true")
    cleanup = p.add_mutually_exclusive_group()
    cleanup.add_argument("--dry-run", action="store_true")
    cleanup.add_argument("--yes", action="store_true", help="apply clean (default is preview)")


def rev_parse(root, *args):
    return git(root, "rev-parse", *args).decode().rstrip("\n")


def common_dir(root):
    if _session and root == WORKSPACE:
        return Path(_session["common"])
    common = Path(rev_parse(root, "--path-format=absolute", "--git-common-dir"))
    if common.name != ".git" or common.resolve() != common:
        raise ValueError("Expected a Git checkout or linked worktree")
    return common


def resolve_revision(root, revision, *, dirty=False):
    if not dirty and git(root, "status", "--porcelain=v1", "-uall", "--ignore-submodules=none"):
        if not revision:
            raise ValueError(
                "Uncommitted changes. Commit, use --revision HEAD to exclude edits, "
                "or --allow-dirty for an experiment."
            )
        print("Using committed files only; local edits are excluded.", file=sys.stderr)
    return rev_parse(root, "--verify", "--end-of-options", f"{revision or 'HEAD'}^{{commit}}")


def environment(path):
    env = os.environ.copy()
    dev = env.get("VIRTUAL_ENV")
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        LEASE,
    ):
        env.pop(key, None)
    venv = environment_path(path)
    env.update(UV_PROJECT_ENVIRONMENT=str(venv), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    paths = env.get("PATH", os.defpath).split(os.pathsep)
    env["PATH"] = os.pathsep.join([str(venv / "bin"), *(p for p in paths if p != f"{dev}/bin")])
    return env


def environment_path(path):
    # Editable installs all point to the same locked execution slot.
    inputs = {str(p.relative_to(path)): digest(p) for p in path.rglob("pyproject.toml")}
    inputs.update(lock=digest(path / "uv.lock"), python=sys.implementation.cache_tag)
    return path.parents[1] / "environments" / fingerprint(inputs)


def run_checked(command, path):
    result = subprocess.run(
        command, cwd=path, env=environment(path), stdout=sys.stderr, check=False
    )
    if result.returncode:
        raise ValueError(f"Snapshot preparation failed: {' '.join(map(str, command))}")


class Workspace:
    def __init__(self, root=WORKSPACE):
        self.root = root.resolve()
        self.common = common_dir(self.root)
        self.store = Store(output_paths(self.root)[1])
        self.path = self.store.path
        self.control = self.common / "tt-workbench"
        self.record = self.store.runtime / "active.json"
        self.lock = self.control / "workspace.lock"
        if self.control.is_symlink() or self.record.is_symlink() or self.lock.is_symlink():
            raise ValueError("Linked workspace control files are unsafe")

    @property
    def python(self):
        return environment_path(self.path) / "bin/python"

    @contextmanager
    def acquire(self, *, wait=False):
        safe_directory(self.control)
        with self.lock.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if not wait:
                    raise ValueError("Snapshot runtime busy; another capture owns it") from None
                print("Waiting for snapshot runtime…", file=sys.stderr, flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
            # Background processes inherit the open description. Never explicitly unlock it.
            yield lock.fileno()

    def inspect(self):
        return self.store.inspect(load(self.record)["snapshot_id"])["commit"]

    def prepare(self, commit, *, snapshot=None):
        if snapshot is None:
            snapshot = self.store.freeze(self.root, commit)["snapshot_id"]
        self.store.extract(snapshot)
        venv = environment_path(self.path)
        if venv.resolve() != venv:
            raise ValueError("Linked snapshot environment")
        run_checked(["uv", "sync", "--quiet", "--locked"], self.path)
        return self.verify(commit)

    def verify(self, commit=None):
        key = load(self.record)["snapshot_id"]
        self.store.verify(key)
        sha = self.inspect()
        if commit and sha != commit:
            raise ValueError("Snapshot revision changed")
        if not self.python.is_file():
            raise ValueError("Missing snapshot environment; run workspace init")
        run_checked(["uv", "sync", "--quiet", "--locked", "--check", "--offline"], self.path)
        run_checked(
            [
                self.python,
                "-IB",
                "-c",
                (
                    "from pathlib import Path; from tt_trace.artifacts import WORKSPACE; "
                    "import profiler, tt_experiments, tt_memory, tt_topology; "
                    "assert WORKSPACE == Path.cwd() and all(Path(m.__file__).resolve().is_relative_to(WORKSPACE) "
                    "for m in (profiler, tt_experiments, tt_memory, tt_topology))"
                ),
            ],
            self.path,
        )
        return sha

    def status(self):
        state = {
            "path": str(self.path),
            "launcher": self.root.name,
            "execution": "snapshot",
            "development": rev_parse(self.root, "HEAD"),
            "store": str(DEFAULT_RUNS.resolve()),
        }
        try:
            with self.acquire():
                if not self.record.exists():
                    return {**state, "status": "absent"}
                return {
                    **state,
                    "status": "ready" if self.python.is_file() else "needs setup",
                    "commit": self.inspect(),
                    **load(self.record),
                }
        except ValueError:
            with self.lock.open() as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {**state, "status": "busy"}
            raise

    def execute(
        self,
        argv,
        output,
        revision=None,
        *,
        saved=None,
        stream=None,
        stdin_json=None,
        snapshot=None,
        dirty=False,
        experimental=False,
        explicit=False,
    ):
        if dirty and (revision or snapshot):
            raise ValueError("Choose --allow-dirty, --revision or --snapshot")
        if saved:
            if saved.get("mode") != "snapshot":
                raise ValueError(
                    "Legacy campaign: use the recorded Workbench revision and original "
                    "workspace protocol (docs/campaigns.md#legacy-recovery)"
                )
            snapshot = saved["snapshot_id"]
            if rev_parse(self.root, "--verify", pin_ref(saved["id"])) != saved["commit"]:
                raise ValueError("Campaign revision does not match its local Git pin")
        with self.store.lease() as archive_fd:
            branch = git(self.root, "branch", "--show-current").decode().strip() or None
            if snapshot:
                manifest = self.store.verify(snapshot)
            else:
                commit = resolve_revision(self.root, revision, dirty=dirty)
                manifest = self.store.freeze(self.root, commit, dirty=dirty)
            source = manifest["source"]
            key = manifest["snapshot_id"]
            commit = source["commit"]
            if source["dirty"] and "benchmark" in argv and not experimental:
                raise ValueError("Official benchmarks require committed sources; use --experiment")
            print(
                f"Frozen source {key} · {commit}" + (" + local edits" if source["dirty"] else ""),
                file=sys.stderr,
                flush=True,
            )
            output = store_for(output, experimental or dirty or source["dirty"], explicit=explicit)
            if any(
                output.is_relative_to(p)
                for p in (
                    self.store.runtime,
                    self.store.root,
                    self.store.root.parent / "environments",
                )
            ):
                raise ValueError("Choose a shared run store outside snapshot storage")
            with self.acquire(wait=stream is None and "validate" not in argv) as fd:
                self.prepare(commit, snapshot=key)
                info = {
                    "mode": "snapshot",
                    "version": PROTOCOL,
                    "snapshot_id": key,
                    "commit": commit,
                    "dirty": source["dirty"],
                    "source_sha256": manifest["source_sha256"],
                    "uv_lock_sha256": digest(self.path / "uv.lock"),
                }
                if saved and info != {k: v for k, v in saved.items() if k != "id"}:
                    raise ValueError(
                        "Saved snapshot identity does not match the pinned environment"
                    )
                lease = {
                    "fd": fd,
                    "archive_fd": archive_fd,
                    "common": str(self.common),
                    "info": info,
                    "store": str(output),
                    "caller": str(self.root),
                    "branch": branch,
                    "cwd": str(Path.cwd()),
                    "explicit": explicit,
                }
                command = [self.python, "-IB", "-m", "profiler", *argv]
                opts = {
                    "cwd": self.path,
                    "env": {**environment(self.path), LEASE: json.dumps(lease)},
                    "pass_fds": (fd, archive_fd),
                }
                if stream is not None:
                    return stream(command, **opts)
                return subprocess.run(
                    command,
                    **opts,
                    input=stdin_json.encode() if stdin_json is not None else None,
                    check=False,
                ).returncode


def pin_ref(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid campaign ID")
    return "refs/tt-workbench/campaigns/" + name


def retain(folder):
    if info := current():
        Store(SHARED_OUTPUT).reference(info["snapshot_id"], folder)


def pin_campaign(folder):
    retain(folder)
    git(common_dir(WORKSPACE), "update-ref", pin_ref(folder.name), current()["commit"], "")


def check_stack(stack):
    if current() and stack == "aligned":
        try:
            run_checked([sys.executable, "scripts/bootstrap.py", "--check"], WORKSPACE)
        except ValueError as exc:
            raise ValueError(
                "Check compiler pins. Review local sources before workspace init --bootstrap"
            ) from exc


def child_options():
    if not _session:
        return {}
    return {
        "pass_fds": (_session["fd"], _session["archive_fd"]),
        "env": {**os.environ, LEASE: json.dumps(_session)},
    }


def attach():
    global _session
    raw = os.environ.pop(LEASE, None)
    if raw is None:
        return
    session = json.loads(raw)
    store = Store(SHARED_OUTPUT)
    info = session["info"]
    lock = Path(session["common"]) / "tt-workbench/workspace.lock"
    if (
        WORKSPACE != store.path
        or Path(sys.prefix) != environment_path(WORKSPACE)
        or not os.path.samestat(os.fstat(session["fd"]), lock.stat())
        or not os.path.samestat(os.fstat(session["archive_fd"]), store.root.stat())
        or load(store.runtime / "active.json")["snapshot_id"] != info["snapshot_id"]
        or store.inspect(info["snapshot_id"])["commit"] != info["commit"]
        or info["version"] != PROTOCOL
        or digest(WORKSPACE / "uv.lock") != info["uv_lock_sha256"]
    ):
        raise ValueError("Invalid snapshot lease")
    for fd in (session["fd"], session["archive_fd"]):
        os.set_inheritable(fd, False)
    _session = session


def pinned_file(path):
    if not _session:
        return path
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(WORKSPACE) or path.resolve() != path or not path.is_file():
        raise ValueError("Choose a configuration inside the frozen snapshot")
    return path


def suite_snapshot(output, name):
    folder = resolve_suite(output, name)
    provenance = load(folder / "suite.json").get("provenance", {})
    if provenance.get("stack") == "reference" or (
        "tt-xla" in provenance.get("repositories", {}) and not provenance.get("stack")
    ):
        raise ValueError("Historical reference suites are available for offline inspection only")
    info = provenance.get("isolation", {})
    return info.get("snapshot_id")


def require_capture_purpose(command, args):
    """Check the outer CLI before freezing sources or touching a capture store."""
    if command not in ("run", "suite"):
        return
    if command == "suite" and (args.retry or args.rerun):
        if args.purpose is not None:
            raise ValueError("--retry and --rerun inherit the saved category; omit --purpose")
    elif args.purpose is None:
        raise ValueError(
            f"tt-profile {command} requires --purpose performance, verification, experiment or diagnostic"
        )


def delegate(argv, *, stdin_json=None):
    # Only routing flags are interpreted by the launcher. Parse the actual request in the snapshot.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options(parser)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--candidate", action="append")
    parser.add_argument("--purpose", type=purpose_id)
    parser.add_argument("--rerun")
    parser.add_argument("--retry")
    args, remaining = parser.parse_known_args(argv)
    if remaining:
        require_capture_purpose(remaining[0], args)
    if args.local:
        raise ValueError("--local is for CPU development and previews; TT jobs require a snapshot")
    if args.allow_dirty and "benchmark" in argv and not args.experimental:
        raise ValueError("Official benchmarks require committed sources; use --experiment")
    experimental = args.experimental or bool(args.candidate) or args.purpose == "candidate"
    output = store_for(args.output or DEFAULT_RUNS, experimental, explicit=args.output is not None)
    if (args.rerun or args.retry) and not (args.revision or args.snapshot or args.allow_dirty):
        args.snapshot = suite_snapshot(output, args.rerun or args.retry)
    return Workspace().execute(
        argv,
        output,
        args.revision,
        snapshot=args.snapshot,
        dirty=args.allow_dirty,
        experimental=experimental,
        explicit=args.output is not None,
        stdin_json=stdin_json,
    )


def _snapshots(args, ws):
    store = ws.store
    if (args.action in ("verify", "show")) != bool(args.id):
        raise ValueError("Supply a snapshot ID only for show or verify")
    if args.action != "clean" and (args.dry_run or args.yes):
        raise ValueError("--dry-run and --yes apply only to clean")
    with store.lease(cleanup=args.action == "clean" and args.yes):
        if args.id:
            entry = store.describe(args.id)
            if args.action == "verify":
                store.verify(args.id)
                entry["verified"] = True
            result = entry
        else:
            result = store.entries()
            if args.action == "clean":
                result = [row for row in result if not row["protected"]]
                if args.yes:
                    for row in result:
                        store.prune(row)
    if args.json or args.id:
        print(json.dumps(result, indent=None if args.json else 2))
    else:
        for row in result:
            print(
                f"{row['snapshot_id']} · {row['source']['commit'][:12]} · {row['bytes']} bytes · "
                f"{len(row['references'])} references · {'protected' if row['protected'] else 'unused'}"
            )
    return 0


def route(args):
    if current():
        args.output = Path(_session["store"])
        args.allow_dirty = current()["dirty"]
        if getattr(args, "config", None) is not None:
            if args.command in ("run", "suite") and str(args.config) == "-":
                return None
            file = Path(_session["cwd"]) / args.config
            try:
                relative = Path(os.path.abspath(file)).relative_to(_session["caller"])
            except ValueError:
                raise ValueError("Choose a committed configuration in this checkout") from None
            args.config = pinned_file(WORKSPACE / relative)
        return None
    if args.command == "snapshot":
        return _snapshots(args, Workspace())
    if args.command == "workspace":
        ws = Workspace()
        if args.action != "init" and (args.revision or args.bootstrap):
            raise ValueError("--revision and --bootstrap apply to workspace init")
        if args.action in ("init", "verify"):
            with ws.store.lease(), ws.acquire():
                if args.action == "verify":
                    ws.verify()
                else:
                    ws.prepare(resolve_revision(ws.root, args.revision))
                    if args.bootstrap:
                        from .build import build_lock

                        with build_lock(True):
                            run_checked([ws.python, "scripts/bootstrap.py"], ws.path)
        result = ws.status()
        if args.action == "list":
            result = [] if result["status"] == "absent" else [result]
        if args.json:
            print(json.dumps(result))
        else:
            for item in result if isinstance(result, list) else [result]:
                print(f"{item['path']} · {item['status']} · {item.get('snapshot_id', '—')}")
        return 0
    return None
