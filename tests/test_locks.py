import hashlib
from pathlib import Path

import pytest

from eightgig_bench.locks import FileLock, HashMismatch, load_locks, verify_file

ROOT = Path(__file__).parents[1]


def test_locks_match_spec():
    locks = load_locks(ROOT / "locks/models.toml")
    assert set(locks) == {"neutrino-2", "bonsai-2.5"}
    assert locks["neutrino-2"].weights.bytes == 4_795_427_584
    assert locks["neutrino-2"].engine_files == []
    assert locks["bonsai-2.5"].weights.sha256.startswith("929560ec9d37")
    assert len(locks["bonsai-2.5"].engine_files) == 2


def test_every_hash_is_a_full_sha256():
    for lock in load_locks(ROOT / "locks/models.toml").values():
        for f in [lock.weights, *lock.engine_files]:
            assert len(bytes.fromhex(f.sha256)) == 32


def test_changed_file_is_refused(tmp_path):
    good = b"weights"
    lock = FileLock("https://example.invalid/f", "f", len(good), hashlib.sha256(good).hexdigest())
    path = tmp_path / "f"
    path.write_bytes(good)
    verify_file(path, lock)
    path.write_bytes(b"weightz")
    with pytest.raises(HashMismatch, match="f"):
        verify_file(path, lock)


def test_short_file_is_refused(tmp_path):
    lock = FileLock("https://example.invalid/f", "f", 7, hashlib.sha256(b"weights").hexdigest())
    (tmp_path / "f").write_bytes(b"wei")
    with pytest.raises(HashMismatch):
        verify_file(tmp_path / "f", lock)
