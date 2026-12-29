"""Pin a clean, detached Workbench checkout for the lifetime of a capture."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from tt_trace.artifacts import DEFAULT_RUNS, WORKSPACE, load, save
from tt_trace.layout import grouped, managed_default, output_paths

from .provenance import git, repository

LEASE = "TT_PROFILE_WORKSPACE_LEASE"
PROTOCOL = 1
_session = None


def options(parser):
    location = parser.add_mutually_exclusive_group()
    location.add_argument(
        "--isolated",
        action="store_true",
        help="use the managed benchmark worktree (group default outside candidate)",
    )
    location.add_argument(
        "--local", action="store_true", help="use this checkout and its own compiler installation"
    )
    parser.add_argument(
        "--revision", help="trusted committed revision for managed execution (default HEAD)"
    )


def isolated_default():
    """Only opt configured groups in. Old checkouts and installed CLIs keep local defaults."""
    return managed_default(WORKSPACE)


def destination(output, *, managed=False):
    """Describe the actual executing checkout, including a detached benchmark."""
    revision = rev_parse(WORKSPACE, "HEAD") if (WORKSPACE / ".git").exists() else "unknown"
    return f"{'bench' if managed else WORKSPACE.name} @ {revision} → {output.resolve()}"


def origin():
    return _session.get("branch") if _session else None


def use_managed(args):
    """Route new work only. Resume always follows the saved campaign identity."""
    if current() or not hasattr(args, "isolated") or args.local or args.allow_dirty:
        return False
    if not isolated_default():
        return False
    if args.command in ("benchmark", "campaign", "smoke", "cache"):
        return True
    if args.command == "build":
        return args.target not in ("viewer", "packages")
    if args.command in ("run", "suite"):
        if args.backend:
            return args.backend == "ttsim"
        if args.config:
            if str(args.config) == "-":
                # Consume the stream once, then forward the original input if
                # the request belongs to the pinned interpreter.
                args.stdin_json = sys.stdin.read()
                config = json.loads(args.stdin_json)
            else:
                config = load(args.config)
            if not isinstance(config, dict):
                raise ValueError("Expected a JSON object in --config")
            return any(
                isinstance(row, dict) and row.get("backend") == "ttsim"
                for row in config.get("profiles", [config])
            )
        if args.command == "suite":
            if args.confirm:
                return True
            if name := args.rerun or args.retry:
                from tt_trace.artifacts import resolve_suite

                config = load(resolve_suite(args.output, name) / "configuration.json")
                return any(row.get("backend") == "ttsim" for row in config["profiles"])
    return False


def add_commands(subs):
    p = subs.add_parser("workspace", help="manage the isolated benchmark checkout")
    p.add_argument("action", choices=("init", "status", "list", "verify"))
    p.add_argument("--revision", help="trusted commit to prepare with init")
    p.add_argument(
        "--stack", choices=("reference", "aligned"), help="also bootstrap TT-XLA sources with init"
    )
    p.add_argument("--json", action="store_true")


def rev_parse(root, *args):
    return git(root, "rev-parse", *args).decode().rstrip("\n")


def common_dir(root):
    common = Path(rev_parse(root, "--path-format=absolute", "--git-common-dir"))
    if common.name != ".git" or common.resolve() != common:
        raise ValueError("Isolation requires a normal Git checkout or linked worktree")
    return common


def resolve_revision(root, revision):
    if git(root, "status", "--porcelain=v1", "-uall", "--ignore-submodules=none"):
        if not revision:
            raise ValueError(
                "Uncommitted changes. Commit first or specify --revision HEAD to exclude them."
            )
        print("Using committed files only; local edits are excluded.", file=sys.stderr)
    return rev_parse(root, "--verify", "--end-of-options", f"{revision or 'HEAD'}^{{commit}}")


def environment(path):
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        LEASE,
    ):
        env.pop(key, None)
    env["UV_PROJECT_ENVIRONMENT"] = str(path / ".venv")
    env["PYTHONNOUSERSITE"] = "1"
    env["PATH"] = os.pathsep.join([str(path / ".venv/bin"), env.get("PATH", os.defpath)])
    return env


def run_checked(command, path):
    result = subprocess.run(
        command, cwd=path, env=environment(path), stdout=sys.stderr, check=False
    )
    if result.returncode:
        raise ValueError(f"Workspace preparation failed: {' '.join(map(str, command))}")


class Workspace:
    def __init__(self, root=WORKSPACE):
        self.root = root.resolve()
        self.common = common_dir(self.root)
        primary = self.common.parent
        if grouped(primary):
            self.path = primary.with_name("bench")
            if primary.name != "main" or not grouped(self.path):
                raise ValueError("Grouped isolation requires main and bench in .tt-workbench")
        else:
            self.path = primary.with_name(primary.name + "-bench")
        self.control = self.common / "tt-workbench"
        self.record = self.control / "workspace.json"
        self.lock = self.control / "workspace.lock"
        self.python = self.path / ".venv/bin/python"
        if self.control.is_symlink() or self.record.is_symlink() or self.lock.is_symlink():
            raise ValueError("Linked workspace control files are unsafe")

    @contextmanager
    def acquire(self, *, wait=False):
        self.control.mkdir(exist_ok=True)
        with self.lock.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if not wait:
                    raise ValueError("Benchmark workspace busy; another capture owns it") from None
                print("Waiting for benchmark workspace…", file=sys.stderr, flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
            # A detached coordinator inherits this open file description. Never
            # explicitly unlock it when the launching process exits.
            yield lock.fileno()

    def identity(self):
        path = self.path
        output_paths(path)  # Reject linked build roots before any managed writes.
        if path.resolve() != path or (path / ".git").is_symlink() or not (path / ".git").is_file():
            raise ValueError(f"Missing or unsafe benchmark worktree: {path}")
        admin = Path(rev_parse(path, "--absolute-git-dir"))
        if (
            common_dir(path) != self.common
            or admin.parent != self.common / "worktrees"
            or admin.resolve() != admin
            or Path((admin / "gitdir").read_text().strip()) != path / ".git"
            or any((path / key).is_symlink() for key in (".venv", "output"))
        ):
            raise ValueError("Unexpected benchmark worktree ownership or linked environment")
        return {"version": PROTOCOL, "worktree": admin.name}

    def inspect(self):
        if not self.record.is_file():
            raise ValueError(f"Unmanaged workspace at {self.path}; refusing to adopt it")
        marker = load(self.record)
        expected = marker.pop("commit", None)
        if marker != self.identity():
            raise ValueError("Benchmark worktree registration changed")
        source = repository(self.path)[0]
        if source["branch"] or source["dirty"]:
            raise ValueError(f"Benchmark worktree must be clean and detached: {self.path}")
        if source["commit"] != expected:
            raise ValueError(f"Benchmark worktree HEAD moved outside Workbench: {self.path}")
        return source["commit"]

    def prepare(self, commit):
        if self.root == self.path:
            raise ValueError("Launch isolation from a development checkout")
        if not git(
            self.root, "ls-tree", commit, "--", "projects/profiler/src/profiler/workspace.py"
        ):
            raise ValueError("Selected revision predates managed workspaces")
        if git(self.root, "ls-tree", commit, "--", ".venv", "output"):
            raise ValueError("Selected revision tracks a reserved workspace directory")
        if grouped(self.path) and not git(
            self.root, "ls-tree", commit, "--", "packages/tt-trace/src/tt_trace/layout.py"
        ):
            raise ValueError("Selected revision predates grouped worktree support")
        if not self.record.exists() and not self.path.exists() and not self.path.is_symlink():
            git(self.root, "worktree", "add", "--detach", str(self.path), commit)
            save(self.record, {**self.identity(), "commit": commit})
        if self.inspect() != commit:
            git(self.path, "checkout", "--detach", "--no-overwrite-ignore", commit)
            save(self.record, {**self.identity(), "commit": commit})
        if self.inspect() != commit:
            raise ValueError("Benchmark worktree revision changed")
        run_checked(["uv", "sync", "--locked"], self.path)
        return self.verify(commit)

    def verify(self, commit=None):
        sha = self.inspect()
        if commit and sha != commit:
            raise ValueError("Benchmark worktree revision changed")
        if not self.python.is_file():
            raise ValueError("Missing benchmark environment; run workspace init")
        run_checked(["uv", "sync", "--locked", "--check", "--offline"], self.path)
        run_checked(
            [
                self.python,
                "-I",
                "-c",
                (
                    "from pathlib import Path; from tt_trace.artifacts import WORKSPACE; "
                    "import profiler, tt_experiments; "
                    "assert WORKSPACE == Path.cwd() and all(Path(m.__file__).resolve().is_relative_to(WORKSPACE) "
                    "for m in (profiler, tt_experiments))"
                ),
            ],
            self.path,
        )
        return sha

    def status(self):
        state = {
            "path": str(self.path),
            "development": rev_parse(self.root, "HEAD"),
            "launcher": self.root.name,
            "store": str(DEFAULT_RUNS.resolve()),
            "execution": "isolated" if managed_default(self.root) else "local",
        }
        if self.lock.exists():
            with self.lock.open() as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if self.record.is_file():
                        state["commit"] = load(self.record).get("commit")
                    return {**state, "status": "busy"}
        if not self.record.exists():
            return {**state, "status": "unmanaged" if self.path.exists() else "absent"}
        sha = self.inspect()
        return {
            **state,
            "status": "ready" if self.python.is_file() else "needs setup",
            "commit": sha,
        }

    def execute(self, argv, output, revision=None, *, saved=None, stream=None, stdin_json=None):
        if saved:
            commit = saved["commit"]
            if not re.fullmatch(r"[0-9a-f]{40,64}", commit):
                raise ValueError("Invalid isolated commit")
            if rev_parse(self.root, "--verify", pin_ref(saved["id"])) != commit:
                raise ValueError("Campaign revision does not match its local Git pin")
        else:
            commit = resolve_revision(self.root, revision)
        output = output.resolve()
        if output.is_relative_to(self.path):
            raise ValueError("Choose a shared run store outside the managed worktree")
        with self.acquire(wait=stream is None and "validate" not in argv) as fd:
            self.prepare(commit)
            info = {
                "mode": "worktree",
                "version": PROTOCOL,
                "workspace_id": "benchmark",
                "commit": commit,
                "requested_revision": revision or "HEAD",
                "uv_lock_sha256": hashlib.sha256((self.path / "uv.lock").read_bytes()).hexdigest(),
            }
            if saved:
                info["requested_revision"] = saved["requested_revision"]
                if info != {k: v for k, v in saved.items() if k != "id"}:
                    raise ValueError(
                        "Saved workspace identity does not match the pinned environment"
                    )
            lease = {
                "fd": fd,
                "info": info,
                "store": str(output),
                "caller": str(self.root),
                "branch": git(self.root, "branch", "--show-current").decode().strip() or None,
                "cwd": str(Path.cwd()),
            }
            command = [self.python, "-I", "-m", "profiler", *argv]
            options = {
                "cwd": self.path,
                "env": {**environment(self.path), LEASE: json.dumps(lease)},
                "pass_fds": (fd,),
            }
            if stream is not None:
                return stream(command, **options)
            return subprocess.run(
                command,
                **options,
                input=stdin_json.encode() if stdin_json is not None else None,
                check=False,
                stdout=subprocess.DEVNULL if saved else None,
            ).returncode


def pin_ref(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid campaign ID")
    return "refs/tt-workbench/campaigns/" + name


def pin_campaign(folder):
    git(WORKSPACE, "update-ref", pin_ref(folder.name), current()["commit"], "")


def check_stack(stack):
    """A clean checkout can still belong to a previous Workbench revision."""
    if current() and stack in ("reference", "aligned"):
        try:
            run_checked(
                [sys.executable, "scripts/bootstrap.py", "--stack", stack, "--check"], WORKSPACE
            )
        except ValueError as exc:
            raise ValueError(
                f"Check isolated compiler pins. Run tt-profile workspace init --stack {stack} "
                f"--revision {current()['commit']} after reviewing local sources."
            ) from exc


def current():
    return _session["info"] if _session else None


def child_options():
    if not _session:
        return {}
    return {"pass_fds": (_session["fd"],), "env": {**os.environ, LEASE: json.dumps(_session)}}


def attach():
    """Accept only a lease inherited by the pinned interpreter or its coordinator."""
    global _session
    raw = os.environ.pop(LEASE, None)
    if raw is None:
        return
    session = json.loads(raw)
    ws = Workspace()
    if (
        WORKSPACE != ws.path
        or Path(sys.prefix) != WORKSPACE / ".venv"
        or not os.path.samestat(os.fstat(session["fd"]), ws.lock.stat())
        or ws.inspect() != session["info"]["commit"]
        or session["info"]["version"] != PROTOCOL
        or hashlib.sha256((WORKSPACE / "uv.lock").read_bytes()).hexdigest()
        != session["info"]["uv_lock_sha256"]
    ):
        raise ValueError("Invalid benchmark workspace lease")
    os.set_inheritable(session["fd"], False)
    _session = session


def pinned_file(path):
    """Interpret checkout-relative configs against the selected commit."""
    if not _session:
        return path
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(WORKSPACE) or path.resolve() != path:
        raise ValueError("Isolated presets must be inside the pinned checkout")
    git(WORKSPACE, "--literal-pathspecs", "ls-files", "--error-unmatch", "--", str(path))
    return path


def delegate(argv, *, stdin_json=None):
    # Only parse routing flags here. Models, patches and defaults belong to
    # the target revision, which may have a different catalogue.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options(parser)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--allow-dirty", action="store_true")
    args, _ = parser.parse_known_args(argv)
    if args.allow_dirty:
        raise ValueError("Isolated execution requires committed sources; omit --allow-dirty")
    return Workspace().execute(argv, args.output, args.revision, stdin_json=stdin_json)


def route(args):
    if current():
        if args.allow_dirty:
            raise ValueError("Isolated execution requires committed sources")
        args.output = Path(_session["store"])
        if getattr(args, "config", None) is not None:
            if args.command in ("run", "suite") and str(args.config) == "-":
                return None  # JSON settings from the interactive capture form.
            file = Path(_session["cwd"]) / args.config
            try:
                relative = Path(os.path.abspath(file)).relative_to(_session["caller"])
            except ValueError:
                raise ValueError("Choose a committed configuration in this checkout") from None
            args.config = pinned_file(WORKSPACE / relative)
        return None
    if args.command == "workspace":
        ws = Workspace()
        if args.action != "init" and (args.revision or args.stack):
            raise ValueError("--revision and --stack apply to workspace init")
        if args.action == "init":
            commit = resolve_revision(ws.root, args.revision)
            with ws.acquire():
                ws.prepare(commit)
                if args.stack:
                    from .build import build_lock

                    with build_lock(True):
                        run_checked(
                            [ws.python, "scripts/bootstrap.py", "--stack", args.stack], ws.path
                        )
        elif args.action == "verify":
            with ws.acquire():
                ws.verify()
        result = ws.status()
        if args.action == "list":
            result = [] if result["status"] == "absent" else [result]
        if args.json:
            print(json.dumps(result))
        else:
            for item in result if isinstance(result, list) else [result]:
                print(f"{item['path']} · {item['status']} · {item.get('commit', '—')}")
        return 0
    if getattr(args, "isolated", False):
        raise ValueError("Use the full --isolated flag")
    if getattr(args, "revision", None) is not None:
        raise ValueError("--revision requires --isolated")
    return None
