import json
import socket
import subprocess
import sys
import time

import httpx
import pytest


@pytest.fixture
def fake_engine(tmp_path):
    """Starts scripted engines and stops them after the test."""
    running = []

    def start(plan: dict, ctx: int = 32768) -> str:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        plan_path = tmp_path / f"plan-{port}.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        command = [sys.executable, "-m", "eightgig_bench.fake_engine", "--port", str(port), "--plan", str(plan_path)]
        process = subprocess.Popen([*command, "--ctx", str(ctx)])
        running.append(process)
        url = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                httpx.get(url + "/health", timeout=1)
                return url
            except httpx.HTTPError:
                time.sleep(0.05)
        raise RuntimeError("fake engine did not start")

    yield start
    for process in running:
        process.kill()
        process.wait()


@pytest.fixture
def git_repo(tmp_path):
    """A small repo with one commit tagged v1-freeze."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q")
    (repo / "code.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "first")
    git("tag", "v1-freeze")
    return repo, git
