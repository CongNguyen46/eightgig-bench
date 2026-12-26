"""Pinned versions, and the check that a file is exactly the pinned one."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path


class HashMismatch(Exception):
    """A file is not byte for byte the one we pinned."""


@dataclass(frozen=True)
class FileLock:
    url: str
    name: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class ModelLock:
    key: str
    title: str
    engine: str
    engine_version: str
    weights: FileLock
    engine_files: list[FileLock]
    sampling: dict


def load_locks(path: Path) -> dict[str, ModelLock]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return {
        key: ModelLock(
            key=key,
            title=m["title"],
            engine=m["engine"],
            engine_version=m["engine_version"],
            weights=FileLock(**m["weights"]),
            engine_files=[FileLock(**f) for f in m.get("engine_files", [])],
            sampling=m["sampling"],
        )
        for key, m in data.items()
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path: Path, lock: FileLock) -> None:
    size = path.stat().st_size
    if size != lock.bytes:
        raise HashMismatch(f"{lock.name}: expected {lock.bytes} bytes, found {size}")
    found = sha256_file(path)
    if found != lock.sha256:
        raise HashMismatch(f"{lock.name}: expected SHA-256 {lock.sha256}, found {found}")
