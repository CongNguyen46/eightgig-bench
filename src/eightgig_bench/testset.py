"""Loads the committed questions, after checking they are exactly the frozen ones."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .locks import HashMismatch
from .models import Question

DATA = Path(__file__).parents[2] / "data" / "v1"


def _expected(root: Path) -> dict[str, str]:
    lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    return {name: digest for digest, name in (line.split("  ") for line in lines)}


def load_part(name: str, root: Path = DATA) -> list[Question]:
    filename = f"{name}.jsonl"
    raw = (root / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != _expected(root).get(filename):
        raise HashMismatch(
            f"{filename} is not the frozen test set. If you cloned on Windows, run: git checkout -- data"
        )
    return [Question(**json.loads(line)) for line in raw.decode("utf-8").splitlines()]


def testset_hash(root: Path = DATA) -> str:
    return hashlib.sha256((root / "SHA256SUMS").read_bytes()).hexdigest()


testset_hash.__test__ = False  # not a pytest test, despite the name
