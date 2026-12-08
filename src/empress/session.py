"""Session management, atomic JSON persistence, provenance events, and exclusive run locks."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any


class EmpressError(RuntimeError):
    """Explicit error raised for invalid state, hardware mismatches, or safety stops."""


def canonical_json(value: Any) -> bytes:
    """Serialize value deterministically, rejecting NaN and Inf."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    """Return SHA-256 hex digest of canonical JSON representation."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: str | Path, value: Any, pretty: bool = True) -> Path:
    """Atomically write JSON (rejecting NaN/Inf) via temporary file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Validate no NaN/Inf before formatting
    canonical_json(value)
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n" if pretty else canonical_json(value).decode("utf-8")
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as f:
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def read_json(path: str | Path) -> Any:
    """Read and parse a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


_ACTIVE_LOCKS: dict[Path, int] = {}


class SessionLock:
    """Exclusive non-blocking POSIX flock on <session>/run.lock (re-entrant within process)."""

    def __init__(self, lock_path: str | Path) -> None:
        self.path = Path(lock_path).resolve()
        self._handle = None
        self._acquired = False

    def __enter__(self) -> "SessionLock":
        depth = _ACTIVE_LOCKS.get(self.path, 0)
        if depth > 0:
            _ACTIVE_LOCKS[self.path] = depth + 1
            self._acquired = True
            return self

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._handle.close()
            self._handle = None
            raise EmpressError(f"Another run holds lock {self.path}: {exc}") from exc
        self._handle.seek(0)
        self._handle.truncate()
        self._handle.write(f"pid={os.getpid()} started={time.time():.3f}\n")
        self._handle.flush()
        _ACTIVE_LOCKS[self.path] = 1
        self._acquired = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._acquired:
            return
        self._acquired = False
        depth = _ACTIVE_LOCKS.get(self.path, 0)
        if depth > 1:
            _ACTIVE_LOCKS[self.path] = depth - 1
            return
        _ACTIVE_LOCKS.pop(self.path, None)
        if self._handle is not None:
            try:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            finally:
                self._handle.close()
                self._handle = None


class Session:
    """Structured run directory with provenance folders and event logging."""

    SUBDIRS = ("patterns", "maps", "captures", "measurements", "passes", "writes")

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in self.SUBDIRS:
            (self.root / sub).mkdir(exist_ok=True)

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def lock(self) -> SessionLock:
        return SessionLock(self.root / "run.lock")

    def event(self, kind: str, **fields: Any) -> dict[str, Any]:
        record = {"time": time.time(), "kind": kind, **fields}
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        atomic_write_json(self.root / "status.json", record)
        return record
