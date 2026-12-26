"""One folder per run: the manifest, every answer, and the rules for resuming and for the freeze."""

from __future__ import annotations

import getpass
import json
import os
import platform
import re
import secrets
import subprocess
import time
from pathlib import Path
from typing import Any

UNFINISHED = ("running", "trial_passed", "stopped")
NOT_CODE = ("results/", "README.md", "docs/")


class IdentityChanged(Exception):
    """Something that affects the results differs from when the run began."""


class NotFrozen(Exception):
    """The code is not exactly the tagged version."""


def results_dir(root: Path, mock: bool = False) -> Path:
    return root / "work" / "fake-results" if mock else root / "results"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Run:
    def __init__(self, path: Path, manifest: dict, records: list[dict]):
        self.path = path
        self.manifest = manifest
        self._records = records

    @classmethod
    def create(cls, root: Path, model: str, identity: dict, mock: bool) -> Run:
        path = results_dir(root, mock) / f"{time.strftime('%Y-%m-%d')}-{model}-{secrets.token_hex(3)}"
        path.mkdir(parents=True)
        manifest = {
            "mock": mock,
            "model": model,
            "status": "running",
            "attempt": 1,
            "started_at": now(),
            "restarts": 0,
            "sessions": [],
            "identity": identity,
        }
        run = cls(path, manifest, [])
        run.save()
        (path / "answers.jsonl").touch()
        return run

    @classmethod
    def open(cls, path: Path) -> Run:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        return cls(path, manifest, _read_answers(path / "answers.jsonl"))

    @classmethod
    def all(cls, root: Path, model: str, mock: bool = False) -> list[Run]:
        """Oldest first. Folders that do not start with a date, such as abandoned ones, are skipped."""
        folders = results_dir(root, mock).glob(f"[0-9]*-{model}-*")
        runs = [cls.open(p) for p in folders if (p / "manifest.json").exists()]
        return sorted(runs, key=lambda r: (r.manifest["started_at"], r.path.name))

    @classmethod
    def find_unfinished(cls, root: Path, model: str, tag: str | None, mock: bool = False) -> Run | None:
        for run in reversed(cls.all(root, model, mock)):
            if run.manifest["identity"].get("freeze_tag") == tag and run.manifest["status"] in UNFINISHED:
                return run
        return None

    def check_identity(self, identity: dict) -> None:
        old = self.manifest["identity"]
        for key in sorted(old.keys() | identity.keys()):
            if old.get(key) != identity.get(key):
                raise IdentityChanged(f"{key} changed from {old.get(key)} to {identity.get(key)}")

    def append(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with (self.path / "answers.jsonl").open("ab") as f:
            f.write(line.encode("utf-8", "replace"))
            f.flush()
            os.fsync(f.fileno())
        self._records.append(record)

    def records(self) -> list[dict]:
        return list(self._records)

    def latest(self, *phases: str) -> dict[str, dict]:
        """The last answer to each question of the 300 and the long prompts, or of the given phases."""
        return {r["id"]: r for r in self._records if r["phase"] in (phases or ("main", "long"))}

    def set_status(self, status: str, **extra: Any) -> None:
        self.manifest |= {"status": status, "updated_at": now(), **extra}
        self.save()

    def save(self) -> None:
        text = json.dumps(self.manifest, ensure_ascii=False, indent=2) + "\n"
        temporary = self.path / "manifest.json.tmp"
        with temporary.open("wb") as f:
            f.write(text.encode("utf-8", "replace"))
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(self.path / "manifest.json")


def _read_answers(path: Path) -> list[dict]:
    """Drops a last line that was cut off by a crash or power loss, on disk too."""
    raw = path.read_bytes()
    records, good = [], 0
    lines = raw.split(b"\n")
    for number, line in enumerate(lines, 1):
        ended = number < len(lines)
        try:
            record = json.loads(line)
        except ValueError:
            if good + len(line) + ended < len(raw):
                raise ValueError(f"{path}: line {number} is damaged") from None
            break
        if not ended:
            break
        records.append(record)
        good += len(line) + 1
    if good < len(raw):
        with path.open("r+b") as f:
            f.truncate(good)
    return records


def redact(value: Any, root: Path) -> Any:
    """Removes the repo path, personal folder, user name and computer name from every string."""
    if isinstance(value, dict):
        return {k: redact(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, root) for v in value]
    if not isinstance(value, str):
        return value
    for path, name in ((root, "<repo>"), (Path.home(), "<home>")):
        parts = [re.escape(p) for p in re.split(r"[\\/]+", str(path)) if p]
        if parts:
            lead = r"[\\/]" if str(path).startswith(("/", "\\")) else ""
            value = re.sub(lead + r"[\\/]+".join(parts), lambda _, n=name: n, value, flags=re.IGNORECASE)
    for word, name in ((platform.node(), "<computer>"), (getpass.getuser(), "<user>")):
        if len(word) >= 3:
            value = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", lambda _, n=name: n, value, flags=re.IGNORECASE)
    return value


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "core.quotePath=false", *args], cwd=root, capture_output=True, text=True, encoding="utf-8"
    )
    if done.returncode:
        raise NotFrozen(done.stderr.strip())
    return done.stdout


def _names(output: str) -> list[str]:
    return [name for name in output.splitlines() if not name.startswith(NOT_CODE)]


def freeze_number(tag: str | None) -> int:
    """v1-freeze is 1, v1-freeze-2 is 2, and so on."""
    number = re.search(r"-(\d+)$", tag or "")
    return int(number[1]) if number else 1


def freeze_tag(root: Path) -> tuple[str, str]:
    """The newest freeze tag and its commit. Refuses if the code differs from it in any way."""
    if not (root / ".git").exists():
        raise NotFrozen("This folder is not a git clone. Get it with git clone, not as a zip file.")
    tags = _git(root, "tag", "--list", "v1-freeze*").split()
    if not tags:
        raise NotFrozen("No v1-freeze tag found. Run: git fetch --tags")
    tag = max(tags, key=freeze_number)
    changed = _names(_git(root, "diff", "--name-only", "--diff-filter=a", tag))
    new = _names(_git(root, "diff", "--name-only", "--diff-filter=A", tag))
    new += _names(_git(root, "ls-files", "--others", "--exclude-standard"))
    advice = [f"The code differs from {tag}, so the result would not be comparable."]
    if changed:
        files = " ".join(f'"{name}"' if " " in name else name for name in changed)
        advice.append(f"Put these files back with: git restore --source {tag} -- {files}")
    if new:
        advice.append(f"Move these new files out of this folder: {', '.join(new)}")
    if changed or new:
        raise NotFrozen("\n".join(advice))
    return tag, _git(root, "rev-parse", f"{tag}^{{commit}}").strip()
