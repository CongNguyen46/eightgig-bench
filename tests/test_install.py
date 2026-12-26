import hashlib
import tomllib
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest

from eightgig_bench import install as install_module
from eightgig_bench.install import download, install
from eightgig_bench.locks import FileLock, HashMismatch, ModelLock

ROOT = Path(__file__).parents[1]
DATA = bytes(range(256)) * 4000


@pytest.fixture
def server():
    """Serves files from a dict and honours Range, like Hugging Face."""

    class Handler(BaseHTTPRequestHandler):
        files = {"/f.bin": DATA}
        ranges = []
        ignore_range = False

        def log_message(self, *args):
            pass

        def do_GET(self):
            body = self.files[self.path]
            wanted = self.headers.get("Range")
            self.ranges.append(wanted)
            start = 0 if self.ignore_range or not wanted else int(wanted.removeprefix("bytes=").rstrip("-"))
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body) - start))
            self.end_headers()
            self.wfile.write(body[start:])

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=httpd.serve_forever, daemon=True).start()
    Handler.url = f"http://127.0.0.1:{httpd.server_port}"
    yield Handler
    httpd.shutdown()
    httpd.server_close()


def lock_for(server, name="f.bin", data=DATA, sha=None):
    return FileLock(f"{server.url}/{name}", name, len(data), sha or hashlib.sha256(data).hexdigest())


def test_download_resumes_and_verifies(tmp_path, server):
    dest = tmp_path / "models" / "f.bin"
    dest.parent.mkdir()
    (tmp_path / "models" / "f.bin.part").write_bytes(DATA[:500_000])
    download(lock_for(server), dest)
    assert dest.read_bytes() == DATA
    assert server.ranges == ["bytes=500000-"]
    assert not dest.with_name("f.bin.part").exists()


def test_server_that_ignores_resume_still_works(tmp_path, server):
    server.ignore_range = True
    (tmp_path / "f.bin.part").write_bytes(DATA[:500_000])
    download(lock_for(server), tmp_path / "f.bin")
    assert (tmp_path / "f.bin").read_bytes() == DATA


def test_finished_part_file_needs_no_download(tmp_path, server):
    (tmp_path / "f.bin.part").write_bytes(DATA)
    download(lock_for(server), tmp_path / "f.bin")
    assert server.ranges == []
    assert (tmp_path / "f.bin").exists()


def test_bad_hash_removes_file(tmp_path, server):
    with pytest.raises(HashMismatch):
        download(lock_for(server, sha="0" * 64), tmp_path / "f.bin")
    assert list(tmp_path.iterdir()) == []


def test_good_file_is_not_downloaded_again(tmp_path, server):
    (tmp_path / "f.bin").write_bytes(DATA)
    download(lock_for(server), tmp_path / "f.bin")
    assert server.ranges == []


def test_damaged_existing_file_is_refused(tmp_path, server):
    (tmp_path / "f.bin").write_bytes(DATA[:-1] + b"x")
    with pytest.raises(HashMismatch):
        download(lock_for(server), tmp_path / "f.bin")


def test_install_prism_unpacks_both_zips(tmp_path, server):
    files = []
    for name, member in (("a.zip", "llama-server.exe"), ("b.zip", "cudart64_13.dll")):
        with zipfile.ZipFile(tmp_path / name, "w") as z:
            z.writestr(member, member)
        data = (tmp_path / name).read_bytes()
        server.files[f"/{name}"] = data
        files.append(lock_for(server, name, data))
    lock = ModelLock("bonsai-2.5", "B", "prism", "v", lock_for(server), files, {})
    install("bonsai-2.5", {"bonsai-2.5": lock}, tmp_path)
    assert (tmp_path / "work/models/f.bin").exists()
    assert (tmp_path / "work/engines/prism/llama-server.exe").read_text() == "llama-server.exe"
    assert (tmp_path / "work/engines/prism/cudart64_13.dll").exists()


def test_install_fermion_uses_the_lock_file(tmp_path, server, monkeypatch):
    calls = []
    monkeypatch.setattr(install_module.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    monkeypatch.setenv("VIRTUAL_ENV", "/elsewhere")
    lock = ModelLock("neutrino-2", "N", "fermion", "v", lock_for(server), [], {})
    install("neutrino-2", {"neutrino-2": lock}, tmp_path)
    ((command, options),) = calls
    assert command == ["uv", "sync", "--locked", "--project", "engines/fermion"]
    assert options["check"] and options["cwd"] == tmp_path
    assert "VIRTUAL_ENV" not in options["env"]


def test_fermion_wheel_hash_in_lock():
    packages = tomllib.loads((ROOT / "engines/fermion/uv.lock").read_text(encoding="utf-8"))["package"]
    found = {p["name"]: {w["url"].rsplit("/", 1)[1]: w["hash"] for w in p.get("wheels", [])} for p in packages}
    wheel = found["fermion-research"]["fermion_research-0.3.37-cp312-cp312-win_amd64.whl"]
    assert wheel == "sha256:398db5f7271fece9c2192f3a404af1753aa74c41b4f6a3652a10d4efeaf353c3"
    assert any("cu128" in name and "win_amd64" in name for name in found["torch"])


def test_damaged_file_says_what_to_do(tmp_path, server):
    (tmp_path / "f.bin").write_bytes(b"x")
    with pytest.raises(HashMismatch, match="Delete .*f.bin.* and run the same command again"):
        download(lock_for(server), tmp_path / "f.bin")
