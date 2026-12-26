import json
import subprocess
import sys
from pathlib import Path

import httpx
import psutil
import pytest

from eightgig_bench import engines
from eightgig_bench.engines import EngineStartError, ServerEngine, make_engine
from eightgig_bench.locks import load_locks

ROOT = Path(__file__).parents[1]
LOCKS = load_locks(ROOT / "locks/models.toml")


def test_fermion_command(tmp_path):
    engine = make_engine("neutrino-2", LOCKS, tmp_path)
    assert engine.command(32768, 5000) == [
        "../engines/fermion/.venv/Scripts/fermion.exe", "serve", "neutrino-2",
        "--ctx", "32768", "--kv", "compact", "--parallel", "1", "--no-spec",
        "--effort", "medium", "--port", "5000",
    ]  # fmt: skip
    assert engine.env["FERMION_NEUTRINO2_MODEL"] == "models/neutrino-2-server.weights"
    assert engine.env["HF_HUB_OFFLINE"] == "1"
    assert engine.sampling == {"temperature": 0.6, "reasoning_effort": "medium", "thinking_budget": 4096}


def test_prism_command(tmp_path):
    engine = make_engine("bonsai-2.5", LOCKS, tmp_path)
    assert engine.command(16384, 5000) == [
        "engines/prism/llama-server.exe", "-m", "models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
        "-c", "16384", "-ngl", "99", "--fit", "off", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1",
        "--no-cache-prompt", "--cache-ram", "0", "--no-context-shift", "--jinja",
        "--reasoning-effort", "medium", "--reasoning-budget", "4096", "--no-ui", "--port", "5000",
    ]  # fmt: skip
    assert engine.sampling == {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}


def test_personal_engine_settings_do_not_leak_in(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "4096")
    monkeypatch.setenv("FERMION_TOOL_LOOP_CUT", "0")
    env = make_engine("neutrino-2", LOCKS, tmp_path).full_env()
    assert "LLAMA_ARG_CTX_SIZE" not in env
    assert "FERMION_TOOL_LOOP_CUT" not in env
    assert env["FERMION_NEUTRINO2_MODEL"]


@pytest.mark.parametrize(("key", "cache"), [("neutrino-2", "compact"), ("bonsai-2.5", None)])
def test_fake_starts_in_folder_with_spaces_and_accents(tmp_path, key, cache):
    engine = make_engine(key, LOCKS, tmp_path / "Máy của tôi", fake_plan={"default": "correct"})
    info = engine.start(32768)
    try:
        assert info.reported_ctx == 32768
        assert info.reported_cache == cache
        assert info.load_s > 0
        assert engine.pids
        assert httpx.get(info.base_url + "/health").status_code == 200
    finally:
        engine.stop()
    assert engine.pids == []


def test_real_context_is_reported(tmp_path):
    engine = make_engine("neutrino-2", LOCKS, tmp_path, fake_plan={"report_ctx": 20000})
    assert engine.start(32768).reported_ctx == 20000
    engine.stop()


def scripted(tmp_path, code):
    path = tmp_path / "engine.py"
    path.write_text(code, encoding="utf-8")
    return ServerEngine("x", {}, tmp_path, lambda ctx, port: [sys.executable, str(path), str(port)], {})


PARENT = """
import subprocess, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"status": "ok", "max_seq": 1}'
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


def test_stop_kills_children(tmp_path):
    engine = scripted(tmp_path, PARENT)
    engine.start(1)
    pids = engine.pids
    assert len(pids) >= 2
    engine.stop()
    assert not any(map(alive, pids))


def test_stop_kills_children_after_the_parent_crashed(tmp_path):
    engine = scripted(tmp_path, PARENT)
    engine.start(1)
    pids = engine.pids
    psutil.Process(engine.process.pid).kill()
    engine.process.wait()
    engine.stop()
    assert not any(map(alive, pids))


def alive(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def test_interrupt_while_loading_stops_the_engine(tmp_path, monkeypatch):
    engine = scripted(tmp_path, "import time; time.sleep(60)")
    started = []
    real = subprocess.Popen

    def popen(*args, **kwargs):
        started.append(real(*args, **kwargs))
        return started[-1]

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(engines.subprocess, "Popen", popen)
    monkeypatch.setattr(engines.time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        engine.start(1)
    assert started[0].poll() is not None


def test_start_error_includes_log_tail(tmp_path):
    engine = scripted(tmp_path, "import sys; print('CUDA out of memory'); sys.exit(3)")
    with pytest.raises(EngineStartError, match="CUDA out of memory"):
        engine.start(1)


def test_missing_program_is_a_start_error(tmp_path):
    engine = ServerEngine("x", {}, tmp_path, lambda ctx, port: ["engines/none.exe"], {})
    with pytest.raises(EngineStartError, match=r"none\.exe"):
        engine.start(1)


def test_never_ready_is_a_start_error(tmp_path):
    engine = scripted(tmp_path, "import time; time.sleep(60)")
    with pytest.raises(EngineStartError, match="not ready"):
        engine.start(1, ready_s=0.5)
    assert engine.pids == []


def test_fake_can_refuse_a_context(tmp_path):
    engine = make_engine("neutrino-2", LOCKS, tmp_path, fake_plan={"refuse_ctx": [32768]})
    with pytest.raises(EngineStartError):
        engine.start(32768)
    assert engine.start(16384).reported_ctx == 16384
    engine.stop()


@pytest.mark.parametrize(
    ("line", "memory"),
    [
        ("CUDA out of memory", True),
        ("ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate CUDA0 buffer of size 5993834848", True),
        ("unable to allocate CUDA0 buffer", True),
        ("not enough free GPU memory to load", True),
        ("The code execution cannot proceed because cudart64_13.dll was not found", False),
    ],
)
def test_start_error_knows_whether_memory_ran_out(tmp_path, line, memory):
    engine = scripted(tmp_path, f"import sys; print({line!r}); sys.exit(3)")
    with pytest.raises(EngineStartError) as e:
        engine.start(1)
    assert e.value.memory is memory


def test_engine_left_by_a_killed_runner_is_stopped(tmp_path):
    engine = scripted(tmp_path, PARENT)
    engine.start(1)
    pids = engine.pids
    try:
        assert engines.stop_leftover(tmp_path) is True  # what the next run does
        assert not any(map(alive, pids))
        assert engines.stop_leftover(tmp_path) is False
    finally:
        engine.stop()


def test_leftover_record_never_stops_another_program(tmp_path):
    engine = scripted(tmp_path, PARENT)
    engine.start(1)
    note = tmp_path / "engine.json"
    old = json.loads(note.read_text(encoding="utf-8"))
    old["engine"] = [[pid, created - 100] for pid, created in old["engine"]]
    note.write_text(json.dumps(old), encoding="utf-8")
    try:
        assert engines.stop_leftover(tmp_path) is False  # same pid, other program
        assert all(map(alive, engine.pids))
    finally:
        engine.stop()


def test_normal_stop_leaves_no_record(tmp_path):
    engine = scripted(tmp_path, PARENT)
    engine.start(1)
    assert (tmp_path / "engine.json").exists()
    engine.stop()
    assert not (tmp_path / "engine.json").exists()


def test_a_second_window_does_not_stop_the_first(tmp_path):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        created = psutil.Process(other.pid).create_time()
        note = {"runner": [other.pid, created], "engine": [[other.pid, created]]}
        (tmp_path / "engine.json").write_text(json.dumps(note), encoding="utf-8")
        with pytest.raises(engines.AlreadyRunning, match="another window"):
            engines.stop_leftover(tmp_path)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()
