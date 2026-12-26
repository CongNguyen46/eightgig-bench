"""The commands: run (what run.ps1 calls) and report."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
from pynvml import NVMLError

from .engines import AlreadyRunning, make_engine, stop_leftover
from .install import install
from .locks import HashMismatch, load_locks
from .monitor import NvmlReader, ScriptedReader
from .report import MODELS, PUBLISHED, published_runs, render, summarise, update_readme, write_summary
from .runner import REPO, run_model
from .store import IdentityChanged, NotFrozen, Run, freeze_tag, results_dir
from .testset import load_part

NEEDED_GB = 25
NEEDED_GB_AFTER_DOWNLOAD = 5
GIB = 1024**3


class Problem(Exception):
    """Something the person at the PC can fix. The message says how."""


def platform_name() -> str:
    return sys.platform


def free_bytes(root: Path) -> int:
    return shutil.disk_usage(root).free


def next_model(root: Path, tag: str | None, trial: bool = False) -> str | None:
    """An unfinished run first, then the first model without an outcome for this freeze."""
    status = {}
    for model in MODELS:
        runs = [r for r in Run.all(root, model) if r.manifest["identity"].get("freeze_tag") == tag]
        states = {r.manifest["status"] for r in runs}
        ended = states & set(PUBLISHED)
        status[model] = "done" if ended else runs[-1].manifest["status"] if runs else "new"
    done = ("done", "trial_passed") if trial else ("done",)
    left = [m for m in MODELS if status[m] not in done]
    begun = [m for m in left if status[m] in ("running", "stopped")]
    return next(iter(begun + left), None)


def check_pc(root: Path) -> tuple[str, NvmlReader]:
    if platform_name() != "win32":
        raise Problem("Real runs need Windows. To try the code without a GPU, add --fake.")
    try:
        reader = NvmlReader()
    except NVMLError as e:
        raise Problem(f"The NVIDIA driver did not answer ({e}). Install the current driver from nvidia.com.") from e
    return freeze_tag(root)[0], reader


def check_disk(root: Path, weights: str) -> None:
    needed = NEEDED_GB_AFTER_DOWNLOAD if (root / "work" / "models" / weights).exists() else NEEDED_GB
    free = free_bytes(root) / 10**9
    if free < needed:
        raise Problem(f"Only {free:.0f} GB of disk space is free. This needs {needed} GB. Free some space first.")


def run(root: Path, model: str | None, trial: bool) -> int:
    tag, reader = check_pc(root)
    if stop_leftover(root / "work"):
        print("Stopped an engine left over from a run that was cut off.")
    published = {m for m in MODELS for r in Run.all(root, m)
                 if r.manifest["identity"].get("freeze_tag") == tag and r.manifest["status"] in PUBLISHED}  # fmt: skip
    model = model or next_model(root, tag, trial)
    if model is None and trial:
        print("Both models have already passed the trial. Run the command without -Trial for the full test.")
        return 0
    if model is None or model in published:
        print("Every model already has its result." if model is None else f"{model} already has its result.")
        update_readme(root)
        print("The table in README.md is up to date.")
        return 0
    locks = load_locks(REPO / "locks" / "models.toml")
    check_disk(root, locks[model].weights.name)
    install(model, locks, root)
    try:
        done = run_model(root, model, make_engine(model, locks, root), reader, trial_only=trial)
    except IdentityChanged as e:
        folder = Run.find_unfinished(root, model, tag).path.name
        raise Problem(
            f"An unfinished run cannot continue: {e}.\n"
            f"Undo that change, or start this model again by renaming results/{folder} to results/abandoned-{folder}. "
            "Keep that folder: the table says how many runs were set aside."
        ) from e
    status = done.manifest["status"]
    if status in PUBLISHED:
        update_readme(root)
        print(f"Saved in results/{done.path.name}. The table in README.md is updated.")
        return 0
    return 0 if status == "trial_passed" else 1


def fake_plan() -> dict:
    """A bit of everything, so the fake table shows each kind of outcome."""
    kinds = {5: "wrong", 11: "limit", 17: "repeat", 23: "too_long"}
    plan = {"default": "correct"}
    for q in load_part("main"):
        for step, kind in kinds.items():
            if q.number % step == 0:
                plan[q.id] = kind
    return plan


def run_fake(root: Path, model: str | None, trial: bool) -> int:
    print("This uses a scripted stand-in, not a real model. The numbers mean nothing.")
    old = results_dir(root, mock=True)
    if old.exists():
        shutil.rmtree(old)
    locks = load_locks(REPO / "locks" / "models.toml")
    for key in [model] if model else MODELS:
        reader = ScriptedReader([GIB // 2, 7 * GIB], [0])
        done = run_model(root, key, make_engine(key, locks, root, fake_plan()), reader, trial_only=trial, mock=True)
        if done.manifest["status"] not in ("complete", "trial_passed"):
            return 1
    summaries = []
    for done in published_runs(root, mock=True):
        summary = summarise(done)
        write_summary(done, summary)
        summaries.append(summary)
    if summaries:
        print(render(summaries, allow_mock=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="eightgig-bench")
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="test the next model, or continue an unfinished run")
    run_parser.add_argument("--model", choices=MODELS)
    run_parser.add_argument("--trial", action="store_true", help="stop after the trial")
    run_parser.add_argument("--fake", action="store_true", help="try everything with a stand-in, no GPU needed")
    report_parser = commands.add_parser("report", help="rebuild the README table from saved answers")
    for p in (run_parser, report_parser):
        p.add_argument("--root", type=Path, default=REPO, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = args.root.absolute()
    try:
        if args.command == "report":
            update_readme(root)
            return 0
        if args.fake:
            return run_fake(root, args.model, args.trial)
        return run(root, args.model, args.trial)
    except KeyboardInterrupt:
        print("\nStopped. Every finished answer is saved. Run the same command to continue.")
        return 130
    except httpx.HTTPError as e:
        print(f"The download stopped ({e}). Run the same command to continue it.")
    except subprocess.CalledProcessError as e:
        print(f"Setting up the engine failed: {' '.join(map(str, e.cmd))} ended with code {e.returncode}.")
    except (Problem, NotFrozen, HashMismatch, AlreadyRunning) as e:
        print(e)
    return 2


if __name__ == "__main__":
    sys.exit(main())
