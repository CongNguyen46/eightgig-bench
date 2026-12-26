import json
import subprocess
from pathlib import Path

import httpx
import pytest

from eightgig_bench import cli
from eightgig_bench.locks import HashMismatch
from eightgig_bench.monitor import ScriptedReader
from eightgig_bench.store import IdentityChanged, Run

README = "# x\n<!-- results:start -->\nNo results yet\n<!-- results:end -->\n"


@pytest.fixture
def pc(git_repo, monkeypatch):
    """A frozen repo on a pretend Windows PC with everything in place, and a runner that does nothing."""
    repo, git = git_repo
    (repo / "README.md").write_text(README, encoding="utf-8", newline="\n")
    ran = []
    monkeypatch.setattr(cli, "platform_name", lambda: "win32")
    monkeypatch.setattr(cli, "NvmlReader", lambda: ScriptedReader([0], [0]))
    monkeypatch.setattr(cli, "free_bytes", lambda root: 100 * 10**9)
    monkeypatch.setattr(cli, "install", lambda key, locks, root: ran.append("install"))

    def run_model(root, model, engine, reader, trial_only=False):
        ran.append((model, trial_only))
        run = Run.create(root, model, {"freeze_tag": "v1-freeze"}, mock=False)
        run.set_status("trial_passed" if trial_only else "stopped")
        return run

    monkeypatch.setattr(cli, "run_model", run_model)
    return repo, ran


def saved(root, model, status):
    run = Run.create(root, model, {"freeze_tag": "v1-freeze"}, mock=False)
    run.set_status(status)
    return run


def call(root, *args):
    return cli.main(["run", "--root", str(root), *args])


@pytest.mark.parametrize(
    ("states", "expected"),
    [
        ({}, "neutrino-2"),
        ({"neutrino-2": "complete"}, "bonsai-2.5"),
        ({"neutrino-2": "did_not_finish"}, "bonsai-2.5"),
        ({"bonsai-2.5": "running"}, "bonsai-2.5"),
        ({"neutrino-2": "trial_failed"}, "neutrino-2"),
        ({"neutrino-2": "trial_passed", "bonsai-2.5": "stopped"}, "bonsai-2.5"),
        ({"neutrino-2": "trial_passed", "bonsai-2.5": "trial_passed"}, "neutrino-2"),
        ({"neutrino-2": "complete", "bonsai-2.5": "does_not_run"}, None),
    ],
)
def test_picks_next_unfinished_model(tmp_path, states, expected):
    for model, status in states.items():
        saved(tmp_path, model, status)
    assert cli.next_model(tmp_path, "v1-freeze") == expected


def test_trial_moves_on_to_the_model_without_a_trial(tmp_path):
    saved(tmp_path, "neutrino-2", "trial_passed")
    assert cli.next_model(tmp_path, "v1-freeze", trial=True) == "bonsai-2.5"
    saved(tmp_path, "bonsai-2.5", "trial_passed")
    assert cli.next_model(tmp_path, "v1-freeze", trial=True) is None


def test_run_installs_then_runs(pc):
    repo, ran = pc
    assert call(repo) == 1  # the pretend run stops early
    assert ran == ["install", ("neutrino-2", False)]
    ran.clear()
    call(repo, "--model", "bonsai-2.5", "--trial")
    assert ran == ["install", ("bonsai-2.5", True)]


def refused(repo, ran, capsys, *words):
    assert call(repo) == 2
    out = capsys.readouterr().out
    assert not [w for w in words if w not in out]
    assert "Traceback" not in out
    assert ("neutrino-2", False) not in ran


def test_missing_freeze_explains_and_exits_2(pc, capsys, git_repo):
    git_repo[1]("tag", "-d", "v1-freeze")
    refused(*pc, capsys, "git fetch --tags")


def test_low_disk_explains_and_exits_2(pc, capsys, monkeypatch):
    monkeypatch.setattr(cli, "free_bytes", lambda root: 10 * 10**9)
    refused(*pc, capsys, "10 GB", "25 GB")


def test_disk_check_is_smaller_once_the_model_is_there(pc, monkeypatch):
    repo, ran = pc
    monkeypatch.setattr(cli, "free_bytes", lambda root: 10 * 10**9)
    weights = repo / "work/models/neutrino-2-server.weights"
    weights.parent.mkdir(parents=True)
    weights.touch()
    (repo / ".git/info/exclude").write_text("work/\n", encoding="utf-8")
    call(repo)
    assert ("neutrino-2", False) in ran


def test_other_systems_explain_and_exit_2(pc, capsys, monkeypatch):
    monkeypatch.setattr(cli, "platform_name", lambda: "linux")
    refused(*pc, capsys, "Windows", "--fake")


def test_missing_driver_explains_and_exits_2(pc, capsys, monkeypatch):
    def broken():
        raise cli.NVMLError(1)

    monkeypatch.setattr(cli, "NvmlReader", broken)
    refused(*pc, capsys, "NVIDIA driver")


@pytest.mark.parametrize(
    ("error", "words"),
    [
        (httpx.ConnectError("no route"), ["download", "same command"]),
        (HashMismatch("f: expected"), ["f: expected"]),
        (subprocess.CalledProcessError(1, ["uv"]), ["uv"]),
    ],
)
def test_install_problems_explain_and_exit_2(pc, capsys, monkeypatch, error, words):
    def broken(*_):
        raise error

    monkeypatch.setattr(cli, "install", broken)
    refused(*pc, capsys, *words)


def test_changed_identity_explains_how_to_start_over(pc, capsys, monkeypatch):
    repo, _ = pc
    saved(repo, "neutrino-2", "stopped")

    def changed(*_, **__):
        raise IdentityChanged("driver changed from 1 to 2")

    monkeypatch.setattr(cli, "run_model", changed)
    assert call(repo) == 2
    out = capsys.readouterr().out
    assert "driver changed from 1 to 2" in out and "abandoned-" in out


def test_ctrl_c_says_how_to_continue(pc, capsys, monkeypatch):
    def interrupted(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_model", interrupted)
    assert call(pc[0]) == 130
    assert "same command" in capsys.readouterr().out


def test_a_published_model_is_not_run_again(pc, capsys, monkeypatch):
    repo, ran = pc
    saved(repo, "neutrino-2", "complete")
    monkeypatch.setattr(cli, "update_readme", lambda root: ran.append("table"))
    assert call(repo, "--model", "neutrino-2") == 0
    assert ran == ["table"]
    assert "already" in capsys.readouterr().out


def test_fake_run_uses_all_300_questions_and_touches_nothing_public(tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8", newline="\n")
    assert call(tmp_path, "--fake") == 0
    out = capsys.readouterr().out
    assert "FAKE RESULTS, NOT A BENCHMARK" in out
    summaries = [json.loads(p.read_text("utf-8")) for p in tmp_path.glob("work/fake-results/*/summary.json")]
    assert {s["model"] for s in summaries} == {"neutrino-2", "bonsai-2.5"}
    assert all(s["status"] == "complete" and s["mock"] and s["answered"] == 300 for s in summaries)
    assert readme.read_text(encoding="utf-8") == README
    assert not (tmp_path / "results").exists()


def test_report_command(tmp_path):
    (tmp_path / "README.md").write_text(README, encoding="utf-8", newline="\n")
    assert cli.main(["report", "--root", str(tmp_path)]) == 0
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == README


def test_launcher_is_plain_ascii():
    """Windows PowerShell 5 reads scripts without a byte order mark in the local code page."""
    (Path(__file__).parents[1] / "run.ps1").read_bytes().decode("ascii")


def test_leftover_engine_is_stopped_before_anything_else(pc, monkeypatch):
    repo, ran = pc
    monkeypatch.setattr(cli, "stop_leftover", lambda work: ran.append(("leftover", work.name)))
    call(repo)
    assert ran[:2] == [("leftover", "work"), "install"]
