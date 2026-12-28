"""Runs one model from start to finish, saving every answer so that it can stop and continue at any point."""

from __future__ import annotations

import ctypes
import json
import math
import platform
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from .client import MAX_TOKENS, SEED, ask, request_body
from .engines import Engine, EngineInfo, EngineStartError
from .locks import load_locks, sha256_file
from .models import Question, Reply, Score
from .monitor import SPILL_BYTES, GpuReader, Monitor
from .repetition import has_repetition
from .scoring import score
from .store import Run, freeze_tag, now, redact
from .testset import load_part, testset_hash

FULL_CTX = 32768
SMALL_CTX = 16384
SMALLEST_USEFUL_CTX = 8000 + MAX_TOKENS
SPEED_ROUNDS = 3
REPEATS = 5
FAILURES_IN_A_ROW = 5
BUSY_BYTES = 1024**3
INTERVAL_S = 0.25
PAUSE_S = 10  # no memory reading for this long means the runner was not running

REPO = Path(__file__).parents[2]


class TrialFailed(Exception):
    """A technical problem that says nothing about the model. The message is shown and saved."""


class Stopped(Exception):
    """Five questions in a row failed. Holds their ids."""


def run_model(
    root: Path, model: str, engine: Engine, reader: GpuReader, trial_only: bool = False, mock: bool = False
) -> Run:
    identity = redact(build_identity(root, model, engine, reader, mock), root)
    run = Run.find_unfinished(root, model, identity["freeze_tag"], mock)
    if run:
        run.check_identity(identity)
        print(f"Continuing {run.path.name}.")
    else:
        run = Run.create(root, model, identity, mock)
        print(f"Starting {run.path.name}.")
    _Session(root, run, engine, reader).go(trial_only)
    return run


def build_identity(root: Path, model: str, engine: Engine, reader: GpuReader, mock: bool) -> dict:
    lock = load_locks(REPO / "locks" / "models.toml")[model]
    tag, commit = (None, None) if mock else freeze_tag(root)
    gpu = reader.describe()
    fermion = lock.engine == "fermion"
    return {
        "freeze_tag": tag,
        "commit": commit,
        "testset_sha256": testset_hash(),
        "weights_sha256": lock.weights.sha256,
        "engine_version": lock.engine_version,
        "engine_sha256": [f.sha256 for f in lock.engine_files]
        or ([sha256_file(REPO / "engines" / "fermion" / "uv.lock")] if fermion else []),
        "settings": {
            "requested_context": FULL_CTX,
            "max_tokens": MAX_TOKENS,
            "seed": f"{SEED} + question number",
            "sampling": engine.sampling,
            "command": engine.command(FULL_CTX, 0),
        },
        "gpu": gpu["name"],
        "gpu_total_bytes": gpu["total_bytes"],
        "driver": gpu["driver"],
        "system": f"{platform.system()} {platform.version()}",
        "python": platform.python_version(),
        "runner": version("eightgig-bench"),
    }


@contextmanager
def keep_awake():
    """Stops Windows from sleeping. The screen may still turn off."""
    if sys.platform != "win32":
        yield
        return
    continuous, system_required = 0x80000000, 0x00000001
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.argtypes = [ctypes.c_uint32]
    set_state(continuous | system_required)
    try:
        yield
    finally:
        set_state(continuous)


def memory_peaks(run: Run) -> tuple[int | None, int | None]:
    """Highest total GPU memory and shared memory since the engine first started at the context it ended up using."""
    rows = _counted(run)
    return max((r[1] for r in rows), default=None), max((r[2] for r in rows if r[2] is not None), default=None)


def memory_before_start(run: Run) -> int | None:
    """GPU memory in use just before the start that reached the highest use.

    A run can be started several times, and the manifest keeps only the figure of the first start. Each start writes one
    reading before it loads the engine, so a start is a reading after a pause, with an engine start before the next one.
    """
    if not (counted := _counted(run)):
        return run.manifest.get("idle_bytes")
    rows = _memory_log(run)
    ready = [datetime.fromisoformat(s["started_at"]).timestamp() for s in run.manifest["sessions"] if "started_at" in s]
    after_pause = [r for i, r in enumerate(rows) if i == 0 or r[0] - rows[i - 1][0] > PAUSE_S]
    ends = [r[0] for r in after_pause[1:]] + [math.inf]
    starts = [r for r, end in zip(after_pause, ends, strict=True) if any(int(r[0]) <= t < end for t in ready)]
    peak_time = max(counted, key=lambda r: r[1])[0]
    before = [r[1] for r in starts if r[0] <= peak_time]
    return before[-1] if before else run.manifest.get("idle_bytes")


def _counted(run: Run) -> list[tuple[float, int, int | None]]:
    since = run.manifest.get("measured_from", 0)
    return [r for r in _memory_log(run) if r[0] >= since]


def _memory_log(run: Run) -> list[tuple[float, int, int | None]]:
    """Time, GPU memory and shared memory of every whole reading."""
    path = run.path / "memory.csv"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        cells = line.split(",")
        if len(cells) != 3 or not cells[1]:
            continue  # cut off by a crash
        try:
            rows.append((float(cells[0]), int(cells[1]), int(cells[2]) if cells[2] else None))
        except ValueError:
            continue
    return rows


class _Session:
    """One invocation of the command, from engine start to engine stop."""

    def __init__(self, root: Path, run: Run, engine: Engine, reader: GpuReader):
        self.root = root
        self.run = run
        self.engine = engine
        self.reader = reader
        self.info: EngineInfo | None = None
        self.failures: list[str] = []

    def go(self, trial_only: bool) -> None:
        self.idle = idle = self.reader.used_bytes()
        self.run.manifest.setdefault("idle_bytes", idle)
        if idle > BUSY_BYTES:
            print(f"Warning: other programs already use {idle / 1024**3:.1f} GB of GPU memory. Close them if you can.")
        if self.run.manifest["status"] == "stopped":
            self.run.manifest["attempt"] = 2
        self.run.set_status("running")
        try:
            with (
                keep_awake(),
                Monitor(self.reader, self.answering_pids, self.run.path / "memory.csv", INTERVAL_S) as monitor,
            ):
                self.monitor = monitor
                self.steps(trial_only)
        finally:
            self.engine.stop()
            self.save_fit()

    def answering_pids(self) -> list[int]:
        """None while the engine loads: loading can use several GB of normal RAM for a few seconds."""
        return self.engine.pids if self.info else []

    def steps(self, trial_only: bool) -> None:
        try:
            if not self.run.manifest.get("trial_passed") and not self.trial():
                self.run.set_status("does_not_run")
                print("The model does not run on this card, not even with 16K of context. That is a result too.")
                return
            if trial_only:
                self.run.set_status("trial_passed")
                return
            self.speed()
            self.questions("main", load_part("main"))
            self.questions("long", load_part(f"long-{self.run.manifest['model']}"))
        except TrialFailed as e:
            other = "bonsai-2.5" if self.run.manifest["model"] == "neutrino-2" else "neutrino-2"
            self.run.set_status("trial_failed", reason=redact(str(e), self.root))
            print(f"The trial failed: {e}\nNo main question was asked, and nothing was published.")
            print(f"Fix this and run the command again. To test the other model first, add: -Model {other}")
            return
        except Stopped as e:
            final = self.run.manifest["attempt"] >= 2
            self.run.set_status("did_not_finish" if final else "stopped", retry=e.args[0])
            print("Five questions in a row failed with engine errors.")
            print("This is the published result." if final else "Run the same command to try once more from there.")
            return
        self.run.set_status("complete", finished_at=now())

    # --- the engine ---

    def start(self, ctx: int) -> None:
        if self.run.manifest.get("context_ok"):
            # The engine may have given less than asked. Every restart must use that same size.
            ctx = min(ctx, self.run.manifest["real_context"])
        print(f"Starting the engine with {ctx} tokens of context. This can take a few minutes.", flush=True)
        self.info = self.engine.start(ctx)
        expected = self.run.manifest.get("real_context", self.info.reported_ctx)
        if self.info.reported_ctx != expected:
            found = self.info.reported_ctx
            self.stop()
            raise EngineStartError(f"the real context changed from {expected} to {found} tokens")
        self.run.manifest["sessions"].append(
            redact(
                {
                    "started_at": now(),
                    "command": self.info.command,
                    "real_context": self.info.reported_ctx,
                    "cache": self.info.reported_cache,
                    "load_s": round(self.info.load_s, 1),
                    "startup_log": self.info.startup_log,
                },
                self.root,
            )
        )
        self.run.save()

    def stop(self) -> None:
        self.engine.stop()
        self.info = None

    def try_once(self, q: Question, settings: dict) -> Reply:
        if self.info is None:
            try:
                self.start(self.run.manifest["context"])
            except EngineStartError as e:
                return Reply(error=f"start: {e}")
        return ask(self.info.base_url, q, settings)

    def try_twice(self, q: Question, settings: dict) -> Reply:
        """After an engine error: restart and ask the same question once more."""
        for last in (False, True):
            reply = self.try_once(q, settings)
            if reply.error in (None, "context_length"):
                self.failures = []
                return reply
            print(f"  Engine error on {q.id}: {reply.error[:100]}", flush=True)
            self.stop()
            if not last:
                self.run.manifest["restarts"] += 1
                self.run.save()
        self.failures.append(q.id)
        return reply

    def save_answer(self, q: Question, phase: str, reply: Reply, settings: dict, **extra) -> dict:
        result = Score(False, None) if q.part == "speed" else score(q, reply)
        saved_reply = asdict(reply)
        saved_reply["error"] = redact(reply.error, self.root)
        record = {
            "id": q.id,
            "number": q.number,
            "part": q.part,
            "phase": phase,
            "attempt": self.run.manifest["attempt"],
            "context": self.run.manifest["context"],
            **extra,
            "request": request_body(q, settings),
            "reply": saved_reply,
            "score": None if q.part == "speed" else asdict(result),
            "repetition": has_repetition(reply.reasoning) or has_repetition(reply.content),
            "time": now(),
        }
        self.run.append(record)
        return record

    def done(self, phase: str) -> dict[str, dict]:
        context = self.run.manifest["context"]
        return {k: r for k, r in self.run.latest(phase).items() if r["context"] == context}

    # --- step 1: does it fit, and does everything work? ---

    def trial(self) -> bool:
        if not self.find_context():
            return False
        if self.idle > BUSY_BYTES and (memory_peaks(self.run)[1] or 0) > SPILL_BYTES:
            raise TrialFailed(self.busy("it used too much normal RAM"))
        questions = load_part("trial")
        for i, q in enumerate(questions, 1):
            if q.id not in self.done("trial"):
                self.save_answer(q, "trial", self.try_twice(q, self.engine.sampling), self.engine.sampling)
                print(f"  Trial question {i} of {len(questions)}", flush=True)
        if problem := self.trial_problem(questions):
            raise TrialFailed(problem)
        self.repeat(questions[:REPEATS])
        self.report_trial(questions)
        self.run.manifest["trial_passed"] = True
        self.run.save()
        return True

    def find_context(self) -> bool:
        m = self.run.manifest
        if "context" in m and m.get("context_ok"):
            if self.info is None:
                try:
                    self.start(m["context"])
                except EngineStartError:
                    self.info = None  # the first question tries again and records what happens
            return True
        for ctx in (FULL_CTX, SMALL_CTX):
            m |= {"context": ctx, "measured_from": round(time.time(), 2)}
            self.run.save()
            problem = self.try_context(ctx)
            if problem is None:
                if self.info.reported_ctx < ctx:
                    self.note_short_context(ctx)
                m |= {"context_ok": True, "real_context": self.info.reported_ctx, "cache": self.info.reported_cache}
                self.run.save()
                return True
            self.stop()
            if self.idle > BUSY_BYTES:
                raise TrialFailed(self.busy(f"it did not work with {ctx} tokens of context: {problem}"))
            m.setdefault("fit_reason", redact(problem, self.root))
            print(f"  Did not work with {ctx} tokens of context: {problem}", flush=True)
        return False

    def note_short_context(self, ctx: int) -> None:
        given = f"the engine gave {self.info.reported_ctx} tokens of context when asked for {ctx}"
        if self.idle > BUSY_BYTES:
            raise TrialFailed(self.busy(given))
        self.run.manifest.setdefault("fit_reason", given)
        print(f"  {given[0].upper()}{given[1:]}. The test continues at that size.", flush=True)

    def busy(self, what: str) -> str:
        used = f"{self.idle / 1024**3:.1f} GB"
        return f"other programs were using {used} of GPU memory, so this is not a fair test. Close them. ({what})"

    def try_context(self, ctx: int) -> str | None:
        try:
            self.start(ctx)
        except EngineStartError as e:
            if not e.memory:
                raise TrialFailed(str(e)) from e
            return str(e)
        if self.info.reported_ctx < SMALLEST_USEFUL_CTX:
            return f"the engine reports a real context of {self.info.reported_ctx} tokens"
        prompts = [q for q in load_part(f"long-{self.run.manifest['model']}") if q.meta.get("trial")]
        fitting = [q for q in prompts if q.meta["tokens"] + MAX_TOKENS <= self.info.reported_ctx]
        q = max(fitting, key=lambda q: q.meta["tokens"])
        reply = ask(self.info.base_url, q, self.engine.sampling)
        self.save_answer(q, "trial", reply, self.engine.sampling)
        return f"the {q.meta['target']}-token prompt failed: {reply.error}" if reply.error else None

    def trial_problem(self, questions: list[Question]) -> str | None:
        done = self.done("trial")
        if failed := [r["id"] for r in done.values() if r["reply"]["error"]]:
            return f"no usable reply to {', '.join(failed)}"
        if not any(r["reply"]["reasoning"] for r in done.values()):
            return "no reply had readable thinking"
        calls = [c for q in questions if q.part == "tool_call" for c in done[q.id]["reply"]["tool_calls"]]
        if not any(_readable(c) for c in calls):
            return "no tool call could be read"
        if self.monitor.samples == 0:
            return "GPU memory could not be recorded"
        return None

    def repeat(self, questions: list[Question]) -> None:
        for q in questions:
            if q.id not in self.done("trial_repeat"):
                self.save_answer(q, "trial_repeat", self.try_twice(q, self.engine.sampling), self.engine.sampling)
        first, second = self.done("trial"), self.done("trial_repeat")
        same = sum(all(first[q.id]["reply"][k] == second[q.id]["reply"][k] for k in _TEXT) for q in questions)
        self.run.manifest["repeat"] = {"asked": len(questions), "matched": same}

    def report_trial(self, questions: list[Question]) -> None:
        done = self.done("trial")
        maths = [done[q.id] for q in questions if q.part == "trial_math"]
        right = sum(r["score"]["correct"] for r in maths)
        print(f"Trial passed. Maths: {right} of {len(maths)} right. This is only a check, not a result.")
        times = [(r["reply"]["ttft_s"] or 0) + (r["reply"]["gen_s"] or 0) for r in (done[q.id] for q in questions)]
        hours = 300 * sum(times) / len(times) / 3600
        print(f"The 300 main questions may take about {hours:.1f} hours. This is an estimate.", flush=True)

    # --- steps 2 to 4 ---

    def speed(self) -> None:
        settings = self.engine.sampling | {"max_tokens": 512}
        asked = {(r["id"], r["round"]) for r in self.run.records() if r["phase"] == "speed"}
        left = [(q, n) for n in range(1, SPEED_ROUNDS + 1) for q in load_part("speed") if (q.id, n) not in asked]
        if not left:
            return
        print("Measuring speed.", flush=True)
        self.try_twice(left[0][0], settings)  # warm-up, not saved
        self.failures = []
        for q, n in left:
            self.save_answer(q, "speed", self.try_twice(q, settings), settings, round=n)
            if len(self.failures) >= FAILURES_IN_A_ROW:
                print("Speed could not be measured. Going on with the questions.")
                break
        self.failures = []

    def questions(self, phase: str, questions: list[Question]) -> None:
        attempt, retry = self.run.manifest["attempt"], self.run.manifest.get("retry", [])
        questions = [q for q in questions if not q.meta.get("trial")]
        answered = self.run.latest(phase)
        left = [q for q in questions if q.id not in answered or (q.id in retry and answered[q.id]["attempt"] < attempt)]
        for q in left:
            place = questions.index(q) + 1
            if phase == "long" and q.meta["tokens"] + MAX_TOKENS > self.run.manifest["real_context"]:
                reply = Reply(error="context_length")
            else:
                reply = self.try_twice(q, self.engine.sampling)
            record = self.save_answer(q, phase, reply, self.engine.sampling)
            outcome = "answered" if record["reply"]["error"] is None else record["score"]["failure"]
            print(f"  {phase} {place} of {len(questions)}: {outcome}", flush=True)
            self.check_failures()

    def check_failures(self) -> None:
        if len(self.failures) >= FAILURES_IN_A_ROW:
            raise Stopped(self.failures[-FAILURES_IN_A_ROW:])

    def save_fit(self) -> None:
        m = self.run.manifest
        if m["status"] == "does_not_run" or (m.get("context_ok") and m["real_context"] < FULL_CTX):
            m["fit"] = "does_not_fit"
        elif m.get("context_ok"):
            spilled = (memory_peaks(self.run)[1] or 0) > SPILL_BYTES
            m["fit"] = "spills" if spilled else "fits"
        self.run.save()


_TEXT = ("content", "reasoning", "tool_calls")


def _readable(call: dict) -> bool:
    try:
        return bool(call["name"]) and isinstance(json.loads(call["arguments"] or "{}"), dict)
    except ValueError:
        return False
