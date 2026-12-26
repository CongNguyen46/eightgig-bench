"""Starts, checks and stops the engines. They run inside work/ with relative paths."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
import psutil

from .locks import ModelLock

READY_S = 600
STOP_S = 30
NOTE = "engine.json"
STARTUP_LINES = 500
PERSONAL_SETTINGS = ("FERMION_", "COLLIDER_", "LLAMA_", "GGML_")


MEMORY_RAN_OUT = re.compile(
    r"out of memory|alloc_failed|(failed|unable) to allocate|(not enough|insufficient)[^\n]{0,40}memory"
    r"|OutOf(Device|Host)?Memory|memory[^\n]{0,40}(is|are) (busy|full|in use)",
    re.IGNORECASE,
)


class EngineStartError(Exception):
    """The engine did not become ready. The message ends with the last lines of its log."""

    def __init__(self, message: str, memory: bool = False):
        super().__init__(message)
        self.memory = memory  # the log says that memory ran out


class AlreadyRunning(Exception):
    """Another window is running the benchmark."""


@dataclass(frozen=True)
class EngineInfo:
    base_url: str
    reported_ctx: int
    reported_cache: str | None
    command: list[str]
    load_s: float
    startup_log: list[str]


class Engine(Protocol):
    key: str
    sampling: dict

    def start(self, ctx: int) -> EngineInfo: ...
    def stop(self) -> None: ...
    @property
    def pids(self) -> list[int]: ...


class ServerEngine:
    def __init__(
        self,
        key: str,
        sampling: dict,
        work: Path,
        command: Callable[[int, int], list[str]],
        env: dict[str, str],
        read: Callable[[str], tuple[int, str | None]] | None = None,
    ):
        self.key = key
        self.sampling = sampling
        self.work = work
        self.command = command
        self.env = env
        self.read = read or read_fermion
        self.process: subprocess.Popen | None = None
        self._tree: dict[int, psutil.Process] = {}

    def full_env(self) -> dict[str, str]:
        inherited = {k: v for k, v in os.environ.items() if not k.upper().startswith(PERSONAL_SETTINGS)}
        return inherited | {"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"} | self.env

    def start(self, ctx: int, ready_s: float = READY_S) -> EngineInfo:
        self.stop()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        command = self.command(ctx, port)
        log_path = self.work / "logs" / f"{self.key}-{time.strftime('%Y%m%d-%H%M%S')}-{port}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Windows looks for a relative program next to us, not in cwd, so give it the full path.
        program = Path(os.path.normpath(self.work.absolute() / command[0]))
        began = time.perf_counter()
        with log_path.open("wb") as log:
            try:
                self.process = subprocess.Popen(
                    command, executable=program, cwd=self.work, env=self.full_env(),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                )  # fmt: skip
            except OSError as e:
                raise EngineStartError(f"{self.key}: could not run {command[0]}: {e.strerror}") from e
        base_url = f"http://127.0.0.1:{port}"
        try:
            self._leave_note()
            self._wait(base_url, began + ready_s, log_path)
            self._leave_note()  # now with the programs it started
            reported_ctx, cache = self.read(base_url)
        except BaseException:
            self.stop()
            raise
        load_s = time.perf_counter() - began
        startup_log = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[:STARTUP_LINES]
        return EngineInfo(base_url, reported_ctx, cache, command, load_s, startup_log)

    def _wait(self, base_url: str, deadline: float, log_path: Path) -> None:
        while True:
            if self.process.poll() is not None:
                raise _start_error(f"{self.key}: stopped while loading.", log_path)
            try:
                if httpx.get(base_url + "/health", timeout=5, trust_env=False, verify=False).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if time.perf_counter() > deadline:
                raise _start_error(f"{self.key}: not ready in time.", log_path)
            time.sleep(0.1)

    @property
    def pids(self) -> list[int]:
        """The engine and everything it started, including children that outlived it."""
        process = self.process  # the monitor thread may ask while stop() runs
        if process is not None:
            try:
                parent = psutil.Process(process.pid)
                for p in [parent, *parent.children(recursive=True)]:
                    self._tree.setdefault(p.pid, p)
            except psutil.NoSuchProcess:
                pass
        return [pid for pid, p in list(self._tree.items()) if _alive(p)]

    def stop(self) -> None:
        if self.process is None:
            return
        self.pids  # noqa: B018  refreshes the list of children
        tree = [p for p in self._tree.values() if _alive(p)]
        for p in tree:
            _quietly(p.terminate)
        _, left = psutil.wait_procs([p for p in tree if _alive(p)], timeout=STOP_S)
        for p in left:
            _quietly(p.kill)
        self.process.wait()
        self.process = None
        self._tree = {}
        (self.work / NOTE).unlink(missing_ok=True)

    def _leave_note(self) -> None:
        """Says what runs, so that the next start can stop it if this program is killed."""
        pids = self.pids
        engine = [[pid, self._tree[pid].create_time()] for pid in pids]
        note = {"runner": [os.getpid(), psutil.Process().create_time()], "engine": engine}
        (self.work / NOTE).write_text(json.dumps(note), encoding="utf-8")


def stop_leftover(work: Path) -> bool:
    """Stops an engine whose runner was killed, because it would still hold the GPU memory."""
    note = work / NOTE
    try:
        saved = json.loads(note.read_text(encoding="utf-8"))
        runner, engine = saved["runner"], saved["engine"]
    except (FileNotFoundError, ValueError, KeyError):
        return False
    if runner[0] != os.getpid() and _same_program(*runner):
        raise AlreadyRunning("The benchmark is already running in another window.")
    left = [p for p in (_same_program(*e) for e in engine) if p]
    for p in list(left):
        try:
            left += p.children(recursive=True)
        except psutil.NoSuchProcess:
            pass
    for p in left:
        _quietly(p.kill)
    psutil.wait_procs([p for p in left if _alive(p)], timeout=STOP_S)
    note.unlink(missing_ok=True)
    return bool(left)


def _same_program(pid: int, created: float) -> psutil.Process | None:
    """Windows reuses process numbers, so the start time must match too."""
    try:
        p = psutil.Process(pid)
        return p if abs(p.create_time() - created) < 1 and _alive(p) else None
    except psutil.Error:
        return None


def _start_error(message: str, log_path: Path) -> EngineStartError:
    return EngineStartError(f"{message}\n{log_tail(log_path)}", bool(MEMORY_RAN_OUT.search(log_tail(log_path, 200))))


def _alive(p: psutil.Process) -> bool:
    try:
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _quietly(action: Callable[[], None]) -> None:
    try:
        action()
    except psutil.NoSuchProcess:
        pass


def log_tail(path: Path, lines: int = 20) -> str:
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def read_fermion(base_url: str) -> tuple[int, str | None]:
    health = httpx.get(base_url + "/health", timeout=30, trust_env=False, verify=False).json()
    return health["max_seq"], health.get("kv_mode")


def read_prism(base_url: str) -> tuple[int, str | None]:
    props = httpx.get(base_url + "/props", timeout=30, trust_env=False, verify=False).json()
    return props["default_generation_settings"]["n_ctx"], None


def fermion_command(ctx: int, port: int) -> list[str]:
    return [
        "../engines/fermion/.venv/Scripts/fermion.exe", "serve", "neutrino-2",
        "--ctx", str(ctx), "--kv", "compact", "--parallel", "1", "--no-spec",
        "--effort", "medium", "--port", str(port),
    ]  # fmt: skip


def prism_command(weights: str) -> Callable[[int, int], list[str]]:
    return lambda ctx, port: [
        "engines/prism/llama-server.exe", "-m", f"models/{weights}",
        "-c", str(ctx), "-ngl", "99", "--fit", "off", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1",
        "--no-cache-prompt", "--cache-ram", "0", "--no-context-shift", "--jinja",
        "--reasoning-effort", "medium", "--reasoning-budget", "4096", "--no-ui", "--port", str(port),
    ]  # fmt: skip


def make_engine(key: str, locks: dict[str, ModelLock], root: Path, fake_plan: dict | None = None) -> Engine:
    lock = locks[key]
    work = root / "work"
    read = {"fermion": read_fermion, "prism": read_prism}[lock.engine]
    if fake_plan is not None:
        work.mkdir(parents=True, exist_ok=True)
        (work / "fake-plan.json").write_text(json.dumps(fake_plan), encoding="utf-8")

        def fake_command(ctx: int, port: int) -> list[str]:
            plan = ["--plan", "fake-plan.json", "--ctx", str(ctx)]
            return [sys.executable, "-m", "eightgig_bench.fake_engine", "--port", str(port), *plan]

        return ServerEngine(key, lock.sampling, work, fake_command, {}, read)
    if lock.engine == "fermion":
        env = {
            "FERMION_NEUTRINO2_MODEL": f"models/{lock.weights.name}",
            "FERMION_HOME": "fermion-home",
            "HF_HUB_OFFLINE": "1",
            "COLLIDER_NO_PREFIX_CACHE": "1",
            "FERMION_NO_PREFIX_AUTOWARM": "1",
        }
        return ServerEngine(key, lock.sampling, work, fermion_command, env, read)
    return ServerEngine(key, lock.sampling, work, prism_command(lock.weights.name), {}, read)
