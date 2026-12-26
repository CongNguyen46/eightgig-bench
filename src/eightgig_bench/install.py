"""Downloads the pinned files into work/ and checks every one of them."""

from __future__ import annotations

import os
import subprocess
import time
import zipfile
from pathlib import Path

import httpx

from .locks import FileLock, HashMismatch, ModelLock, verify_file


def download(lock: FileLock, dest: Path) -> None:
    """Continues a half-finished download. Only a verified file ever gets the final name."""
    if dest.exists():
        try:
            verify_file(dest, lock)
        except HashMismatch as e:
            raise HashMismatch(f"{e}\nDelete {dest} and run the same command again.") from None
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have != lock.bytes:
        _fetch(lock, part, have if have < lock.bytes else 0)
    try:
        verify_file(part, lock)
    except HashMismatch:
        part.unlink()
        raise
    part.replace(dest)


def _fetch(lock: FileLock, part: Path, have: int) -> None:
    headers = {"Range": f"bytes={have}-"} if have else {}
    with httpx.stream("GET", lock.url, headers=headers, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        if response.status_code != 206:
            have = 0
        shown = time.monotonic()
        with part.open("ab" if have else "wb") as f:
            for block in response.iter_bytes(1024 * 1024):
                f.write(block)
                have += len(block)
                if time.monotonic() - shown > 10:
                    shown = time.monotonic()
                    print(f"  {lock.name}: {have / lock.bytes:.0%} of {lock.bytes / 1e9:.1f} GB", flush=True)


def install(key: str, locks: dict[str, ModelLock], root: Path) -> None:
    lock = locks[key]
    work = root / "work"
    print(f"Checking files for {lock.title}. The first time downloads several GB.", flush=True)
    download(lock.weights, work / "models" / lock.weights.name)
    for f in lock.engine_files:
        archive = work / "downloads" / f.name
        download(f, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(work / "engines" / lock.engine)
    if lock.engine == "fermion":
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
        subprocess.run(["uv", "sync", "--locked", "--project", "engines/fermion"], cwd=root, env=env, check=True)
