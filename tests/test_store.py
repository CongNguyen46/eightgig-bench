import getpass
import json
import platform
from pathlib import Path

import pytest

from eightgig_bench.store import IdentityChanged, NotFrozen, Run, freeze_tag, redact

IDENTITY = {"freeze_tag": "v1-freeze", "driver": "1.0", "settings": {"seed": 1}}


def make(root, model="neutrino-2", identity=IDENTITY, mock=False):
    return Run.create(root, model, identity, mock)


def record(id, phase="main", **more):
    return {"id": id, "phase": phase, "attempt": 1, "reply": {"error": None}, **more}


def test_create_and_find_again(tmp_path):
    run = make(tmp_path)
    assert run.path.parent == tmp_path / "results"
    assert "-neutrino-2-" in run.path.name
    found = Run.find_unfinished(tmp_path, "neutrino-2", "v1-freeze")
    assert found.path == run.path
    assert found.manifest == run.manifest
    assert Run.find_unfinished(tmp_path, "bonsai-2.5", "v1-freeze") is None


@pytest.mark.parametrize("status", ["complete", "did_not_finish", "does_not_run", "trial_failed"])
def test_ended_runs_are_not_resumed(tmp_path, status):
    make(tmp_path).set_status(status)
    assert Run.find_unfinished(tmp_path, "neutrino-2", "v1-freeze") is None


@pytest.mark.parametrize("status", ["running", "trial_passed", "stopped"])
def test_unfinished_runs_are_resumed(tmp_path, status):
    make(tmp_path).set_status(status, reason="why")
    run = Run.find_unfinished(tmp_path, "neutrino-2", "v1-freeze")
    assert run.manifest["status"] == status
    assert run.manifest["reason"] == "why"


def test_older_freeze_and_abandoned_runs_are_left_alone(tmp_path):
    run = make(tmp_path)
    assert Run.find_unfinished(tmp_path, "neutrino-2", "v1-freeze-2") is None
    run.path.rename(run.path.with_name("abandoned-" + run.path.name))
    assert Run.find_unfinished(tmp_path, "neutrino-2", "v1-freeze") is None


def test_fake_runs_live_in_work(tmp_path):
    run = make(tmp_path, mock=True)
    assert run.path.parent == tmp_path / "work" / "fake-results"
    assert run.manifest["mock"] is True
    assert Run.find_unfinished(tmp_path, "neutrino-2", "v1-freeze") is None
    assert Run.find_unfinished(tmp_path, "neutrino-2", "v1-freeze", mock=True).path == run.path


def test_records_survive_reopening(tmp_path):
    run = make(tmp_path)
    run.append(record("a", text="phở 🍜 \u2028 end"))
    run.append(record("a", n=2))
    run.append(record("a", phase="trial"))
    again = Run.open(run.path)
    assert len(again.records()) == 3
    assert again.records()[0]["text"] == "phở 🍜 \u2028 end"
    assert again.latest()["a"]["n"] == 2
    assert b"\r" not in (run.path / "answers.jsonl").read_bytes()


@pytest.mark.parametrize("damage", ['{"id": "b", "pha', '{"id": "b", "pha\n', "\x00\x00\x00", '{"id": "b"}'])
def test_half_written_last_line_is_dropped(tmp_path, damage):
    run = make(tmp_path)
    run.append(record("a"))
    with (run.path / "answers.jsonl").open("a", encoding="utf-8", newline="") as f:
        f.write(damage)
    again = Run.open(run.path)
    assert [r["id"] for r in again.records()] == ["a"]
    again.append(record("c"))
    assert [r["id"] for r in Run.open(run.path).records()] == ["a", "c"]


def test_damage_in_the_middle_is_an_error(tmp_path):
    run = make(tmp_path)
    (run.path / "answers.jsonl").write_text('broken\n{"id": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        Run.open(run.path)


def test_identity_change_names_the_field(tmp_path):
    run = make(tmp_path)
    run.check_identity(json.loads(json.dumps(IDENTITY)))
    with pytest.raises(IdentityChanged, match=r"driver.*1\.0.*2\.0"):
        run.check_identity(IDENTITY | {"driver": "2.0"})


def test_redact(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: Path("/home/lan"))
    monkeypatch.setattr(getpass, "getuser", lambda: "lan")
    monkeypatch.setattr(platform, "node", lambda: "LAN-PC")
    root = Path("/home/lan/bench")
    given = {"a": ["/home/lan/bench/work/x", r"\home\lan\bench\y", "/home/lan/z on lan-pc by Lan", 3], "b": "planet"}
    assert redact(given, root) == {"a": ["<repo>/work/x", r"<repo>\y", "<home>/z on <computer> by <user>", 3], "b": "planet"}


def test_freeze_accepts_a_clean_tag(git_repo):
    repo, _ = git_repo
    tag, commit = freeze_tag(repo)
    assert tag == "v1-freeze"
    assert len(commit) == 40


def test_code_change_after_freeze_is_refused(git_repo):
    repo, git = git_repo
    (repo / "code.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(NotFrozen, match=r"code\.py"):
        freeze_tag(repo)
    git("commit", "-qam", "changed")
    with pytest.raises(NotFrozen, match=r"code\.py"):
        freeze_tag(repo)


def test_new_code_file_after_freeze_is_refused(git_repo):
    repo, _ = git_repo
    (repo / "extra.py").write_text("", encoding="utf-8")
    with pytest.raises(NotFrozen, match=r"extra\.py"):
        freeze_tag(repo)


def test_new_results_and_readme_do_not_break_freeze(git_repo):
    repo, git = git_repo
    (repo / "README.md").write_text("table\n", encoding="utf-8")
    for folder in ("results/r1", "docs"):
        (repo / folder).mkdir(parents=True)
        (repo / folder / "f.txt").write_text("", encoding="utf-8")
    assert freeze_tag(repo)[0] == "v1-freeze"
    git("add", ".")
    git("commit", "-qm", "results")
    assert freeze_tag(repo)[0] == "v1-freeze"


def test_newest_freeze_wins(git_repo):
    repo, git = git_repo
    for n in (2, 10):
        (repo / "code.py").write_text(f"x = {n}\n", encoding="utf-8")
        git("commit", "-qam", str(n))
        git("tag", f"v1-freeze-{n}")
    assert freeze_tag(repo)[0] == "v1-freeze-10"


def test_advice_works_in_windows_powershell(git_repo):
    repo, _ = git_repo
    (repo / "extra.py").write_text("", encoding="utf-8")
    with pytest.raises(NotFrozen) as e:
        freeze_tag(repo)
    assert "&&" not in str(e.value)


def test_missing_tag_and_missing_git_explain(git_repo, tmp_path):
    repo, git = git_repo
    git("tag", "-d", "v1-freeze")
    with pytest.raises(NotFrozen, match="git fetch --tags"):
        freeze_tag(repo)
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(NotFrozen, match="git clone"):
        freeze_tag(plain)


def test_freeze_advice_keeps_results(git_repo):
    repo, git = git_repo
    (repo / "code.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "extra.py").write_text("", encoding="utf-8")
    with pytest.raises(NotFrozen) as e:
        freeze_tag(repo)
    text = str(e.value)
    assert "git restore --source v1-freeze -- code.py" in text
    assert "extra.py" in text.split("--source")[1]
    assert "stash" not in text and "checkout" not in text


def test_tag_order_ignores_personal_git_settings(git_repo):
    repo, git = git_repo
    git("config", "versionsort.suffix", "-")
    git("tag", "v1-freeze-2")
    assert freeze_tag(repo)[0] == "v1-freeze-2"
