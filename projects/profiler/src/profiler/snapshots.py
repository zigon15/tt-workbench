"""Content-addressed Workbench sources. No checkout, index writes or Git filters."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from tt_trace.artifacts import load, save

from .provenance import digest, git, repository

ID = re.compile("[0-9a-f]{64}")
RESERVED = {".git", ".venv", "output", "__pycache__"}
ARCHIVE = "source.zip"


def fingerprint(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def safe_directory(path):
    if path.resolve() != path:
        raise ValueError(f"Linked snapshot directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _validate(files):
    for name, item in files.items():
        path = Path(name)
        if (
            not name
            or path.is_absolute()
            or path.as_posix() != name
            or set(path.parts) & (RESERVED | {"..", "."})
            or any(str(parent) in files for parent in path.parents)
            or item["mode"] not in ("100644", "100755", "120000")
        ):
            raise ValueError(f"Unsafe or unsupported snapshot path: {name}")
        if item["mode"] == "120000":
            target = Path(item["link"])
            destination = os.path.normpath(path.parent / target)
            if (
                target.is_absolute()
                or destination not in files
                or files[destination]["mode"] == "120000"
            ):
                raise ValueError(f"Unsafe snapshot link: {name}")
    if "projects/profiler/src/profiler/snapshots.py" not in files or "uv.lock" not in files:
        raise ValueError(
            "Revision predates snapshot execution; use its original CLI for legacy recovery"
        )


def _committed(root, commit):
    rows = []
    for record in git(root, "ls-tree", "-rz", commit).split(b"\0"):
        if record:
            prefix, name = record.split(b"\t", 1)
            mode, kind, sha = prefix.split()
            if kind != b"blob":
                raise ValueError(f"Unsupported Workbench submodule: {os.fsdecode(name)}")
            rows.append((os.fsdecode(name), mode.decode(), sha))
    # One batch, including binary files. Preserve exact patch bytes and executable bits.
    from subprocess import run

    result = run(
        ["git", "-C", root, "cat-file", "--batch"],
        input=b"".join(sha + b"\n" for _, _, sha in rows),
        capture_output=True,
        check=True,
    ).stdout
    offset = 0
    for name, mode, sha in rows:
        end = result.index(b"\n", offset)
        oid, kind, length = result[offset:end].split()
        offset = end + 1 + int(length)
        if oid != sha or kind != b"blob" or result[offset : offset + 1] != b"\n":
            raise ValueError("Invalid Git object stream")
        yield name, mode, result[end + 1 : offset]
        offset += 1


def _working(root):
    names = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for raw in sorted(set(names.split(b"\0")) - {b""}):
        name = os.fsdecode(raw)
        path = root / name
        if path.parent.resolve() != path.parent:
            raise ValueError(f"Linked source directory: {name}")
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            continue  # tracked deletion
        if stat.S_ISLNK(mode):
            yield name, "120000", os.readlink(os.fsencode(path))
        elif stat.S_ISREG(mode):
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
                yield name, "100755" if mode & stat.S_IXUSR else "100644", stream.read()
        else:
            raise ValueError(f"Unsupported source file: {name}")


def _entry(mode, data):
    result = {"mode": mode, "sha256": hashlib.sha256(data).hexdigest()}
    if mode == "120000":
        result["link"] = os.fsdecode(data)
    return result


def _index(rows, archive=None):
    files = {}
    for name, mode, data in rows:
        files[name] = _entry(mode, data)
        if archive is not None:
            archive.writestr(name, data)
    _validate(files)
    return files


def _check_id(key):
    if not ID.fullmatch(key):
        raise ValueError("Expected a full snapshot ID")


class Store:
    def __init__(self, output):
        self.root = output / "snapshots"
        self.runtime = output / ".tt-runtime"
        self.path = self.runtime / "source"

    @contextmanager
    def lease(self, *, cleanup=False):
        """Cover publication, queueing, execution and background handoff."""
        fd = os.open(safe_directory(self.root), os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB if cleanup else fcntl.LOCK_SH)
            except BlockingIOError:
                raise ValueError("Snapshots are in use; cleanup refused") from None
            yield fd
        finally:
            os.close(fd)

    def freeze(self, root, commit, *, dirty=False):
        """Publish atomically. Capture a dirty working tree twice to detect concurrent edits."""
        if dirty:
            source = repository(root)[0]
            if source["commit"] != commit:
                raise ValueError("HEAD changed during snapshot")
            dirty = source["dirty"]
        if not dirty:
            subject = (
                git(root, "log", "-1", "--format=%s", commit).decode(errors="replace").rstrip()
            )
            source = {"commit": commit, "subject": subject, "branch": None, "dirty": False}
        with tempfile.TemporaryDirectory(dir=safe_directory(self.root)) as tmp:
            folder = Path(tmp)
            with ZipFile(folder / ARCHIVE, "w", ZIP_DEFLATED, compresslevel=3) as archive:
                files = _index(_working(root) if dirty else _committed(root, commit), archive)
            if dirty and (_index(_working(root)) != files or repository(root)[0] != source):
                raise ValueError("Source changed while freezing; retry the snapshot")
            identity = {"version": 1, "source": source, "source_sha256": fingerprint(files)}
            key = fingerprint(identity)
            save(folder / "files.json", files)
            save(
                folder / "manifest.json",
                {
                    **identity,
                    "snapshot_id": key,
                    "archive_sha256": digest(folder / ARCHIVE),
                    "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                },
            )
            try:
                folder.rename(self.root / key)
            except OSError:
                if not (self.root / key).is_dir():
                    raise
        return self.verify(key)

    def metadata(self, key):
        _check_id(key)
        folder = self.root / key
        if folder.resolve() != folder or not folder.is_dir():
            raise ValueError(f"Missing or linked snapshot: {key}")
        for name in (ARCHIVE, "manifest.json", "files.json"):
            if (folder / name).is_symlink() or not (folder / name).is_file():
                raise ValueError(f"Unsafe snapshot file: {name}")
        manifest = load(folder / "manifest.json")
        files = load(folder / "files.json")
        identity = {k: manifest[k] for k in ("version", "source", "source_sha256")}
        if (
            identity["version"] != 1
            or manifest["snapshot_id"] != key
            or fingerprint(identity) != key
            or fingerprint(files) != identity["source_sha256"]
        ):
            raise ValueError(f"Snapshot identity mismatch: {key}")
        _validate(files)
        return manifest, files

    def verify(self, key, destination=None):
        manifest, files = self.metadata(key)
        path = self.root / key / ARCHIVE
        if digest(path) != manifest["archive_sha256"]:
            raise ValueError(f"Snapshot archive changed: {key}")
        try:
            with ZipFile(path) as archive:
                if sorted(archive.namelist()) != sorted(files):
                    raise ValueError("Snapshot file list changed")
                for name, expected in files.items():
                    data = archive.read(name)
                    if _entry(expected["mode"], data) != expected:
                        raise ValueError(f"Snapshot content changed: {name}")
                    if destination:
                        target = destination / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if expected["mode"] == "120000":
                            target.symlink_to(expected["link"])
                        else:
                            target.write_bytes(data)
                            target.chmod(0o555 if expected["mode"] == "100755" else 0o444)
        except BadZipFile as exc:
            raise ValueError("Corrupt snapshot archive") from exc
        return manifest

    def inspect(self, key):
        manifest, files = self.metadata(key)
        if self.path.resolve() != self.path or not self.path.is_dir():
            raise ValueError("Unsafe snapshot runtime")
        seen = set()
        for path in self.path.rglob("*"):
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                continue
            name = str(path.relative_to(self.path))
            if stat.S_ISLNK(mode):
                entry = _entry("120000", os.readlink(os.fsencode(path)))
            elif stat.S_ISREG(mode):
                entry = {"mode": "100755" if mode & 0o100 else "100644", "sha256": digest(path)}
            else:
                raise ValueError(f"Unsupported snapshot entry: {name}")
            if entry != files.get(name):
                raise ValueError(f"Snapshot source changed: {name}")
            seen.add(name)
        if seen != set(files):
            raise ValueError("Snapshot files missing")
        return manifest["source"]

    def extract(self, key):
        """One reusable execution slot, always replaced under the workspace lock."""
        safe_directory(self.runtime)
        marker = self.runtime / "active.json"
        if marker.is_symlink() or self.path.is_symlink():
            raise ValueError("Linked snapshot runtime")
        if self.path.exists():
            if not marker.is_file():
                raise ValueError("Refusing to replace an unmanaged snapshot directory")
            previous = load(marker)["snapshot_id"]
            self.inspect(previous)
            if previous == key:
                return
        with tempfile.TemporaryDirectory(dir=self.runtime) as tmp:
            staged = Path(tmp) / "source"
            staged.mkdir()
            self.verify(key, staged)
            if self.path.exists():
                shutil.rmtree(self.path)
            save(marker, {"snapshot_id": key})
            staged.rename(self.path)

    def reference(self, key, folder):
        """Durable pins include custom stores; missing stores never imply permission to prune."""
        _check_id(key)
        refs = safe_directory(self.root / key / "references")
        save(refs / (fingerprint(str(folder)) + ".json"), {"path": str(folder)})

    def describe(self, key):
        manifest, _ = self.metadata(key)
        folder = self.root / key
        marker = self.runtime / "active.json"
        current = marker.is_file() and load(marker)["snapshot_id"] == key
        refs = sorted(load(p)["path"] for p in (folder / "references").glob("*.json"))
        return {
            **manifest,
            "bytes": (folder / ARCHIVE).stat().st_size,
            "references": refs,
            "extracted": current,
            "protected": bool(current or refs or manifest["source"]["dirty"]),
        }

    def entries(self):
        return [self.describe(p.name) for p in sorted(self.root.iterdir()) if ID.fullmatch(p.name)]

    def prune(self, entry):
        key = entry["snapshot_id"]
        if self.describe(key)["protected"]:
            raise ValueError("Snapshot is protected")
        self.verify(key)
        folder = self.root / key
        if {p.name for p in folder.iterdir()} != {ARCHIVE, "manifest.json", "files.json"}:
            raise ValueError("Unexpected files in snapshot; cleanup refused")
        shutil.rmtree(folder)
