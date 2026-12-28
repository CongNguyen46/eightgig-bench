import json
import time
from collections import Counter
from pathlib import Path

import pytest

from eightgig_bench import runner
from eightgig_bench.engines import make_engine
from eightgig_bench.locks import load_locks
from eightgig_bench.monitor import SPILL_BYTES, ScriptedReader
from eightgig_bench.runner import run_model
from eightgig_bench.store import IdentityChanged, Run
from eightgig_bench.testset import load_part

ROOT = Path(__file__).parents[1]
LOCKS = load_locks(ROOT / "locks/models.toml")
GIB = 1024**3
LONG_26K = "trial_long_26000_2"
LONG_8K = "trial_long_8000_2"
SMALL = load_part("main")[:12]


@pytest.fixture(autouse=True)
def small_set(monkeypatch):
    monkeypatch.setattr(runner, "load_part", lambda name: SMALL if name == "main" else load_part(name))
    monkeypatch.setattr(runner, "INTERVAL_S", 0.01)


def go(root, plan=None, shared=0, model="neutrino-2", driver="1", **options):
    reader = ScriptedReader([GIB // 2, 7 * GIB], [shared])
    reader.driver = driver
    engine = make_engine(model, LOCKS, root, fake_plan={"default": "correct"} | (plan or {}))
    run = run_model(root, model, engine, reader, mock=True, **options)
    assert engine.pids == []
    return run


def phases(run):
    return Counter(r["phase"] for r in run.records())


def interrupt_after(monkeypatch, phase, count):
    """Ctrl+C while the question after `count` answers of a phase is being asked."""
    real = runner.ask
    ids = {q.id for q in SMALL}
    seen = []

    def ask(base_url, q, settings):
        if phase == "main" and q.id in ids or q.part == phase:
            seen.append(q.id)
            if len(seen) > count:
                raise KeyboardInterrupt
        return real(base_url, q, settings)

    monkeypatch.setattr(runner, "ask", ask)
    return lambda: monkeypatch.setattr(runner, "ask", real)


def test_full_run_is_complete_and_marked_mock(tmp_path):
    run = go(tmp_path)
    m = run.manifest
    assert m["status"] == "complete" and m["mock"] is True
    assert phases(run) == {"trial": 26, "trial_repeat": 5, "speed": 15, "main": 12, "long": 15}
    assert all(r["score"]["correct"] for r in run.records() if r["phase"] in ("main", "long"))
    assert (m["fit"], m["context"], m["real_context"], m["cache"]) == ("fits", 32768, 32768, "compact")
    assert m["repeat"] == {"asked": 5, "matched": 5}
    assert m["restarts"] == 0
    assert m["idle_bytes"] == GIB // 2
    assert m["sessions"][0]["command"]
    assert m["identity"]["settings"]["max_tokens"] == 6144


def test_order_of_steps(tmp_path):
    order = []
    for r in go(tmp_path).records():
        if r["phase"] not in order:
            order.append(r["phase"])
    assert order == ["trial", "trial_repeat", "speed", "main", "long"]


def test_records_hold_request_and_reply(tmp_path):
    r = next(r for r in go(tmp_path).records() if r["phase"] == "main")
    assert r["request"]["seed"] == 20261226 + r["number"]
    assert r["request"]["temperature"] == 0.6
    assert r["reply"]["finish_reason"] in ("stop", "tool_calls")
    assert r["repetition"] is False
    assert r["time"]


def test_resume_asks_only_missing_questions(tmp_path, monkeypatch):
    undo = interrupt_after(monkeypatch, "main", 5)
    with pytest.raises(KeyboardInterrupt):
        go(tmp_path)
    undo()
    run = go(tmp_path)
    assert run.manifest["status"] == "complete"
    assert phases(run) == {"trial": 26, "trial_repeat": 5, "speed": 15, "main": 12, "long": 15}
    assert len(run.manifest["sessions"]) == 2
    assert len(list((tmp_path / "work/fake-results").iterdir())) == 1


@pytest.mark.parametrize(("part", "count"), [("trial_math", 3), ("trial_math", 22), ("speed", 6)])
def test_resume_inside_the_trial_and_speed_steps(tmp_path, monkeypatch, part, count):
    undo = interrupt_after(monkeypatch, part, count)
    with pytest.raises(KeyboardInterrupt):
        go(tmp_path)
    undo()
    run = go(tmp_path)
    assert run.manifest["status"] == "complete"
    assert phases(run) == {"trial": 26, "trial_repeat": 5, "speed": 15, "main": 12, "long": 15}


def test_half_written_last_line_is_dropped_and_asked_again(tmp_path, monkeypatch):
    undo = interrupt_after(monkeypatch, "main", 5)
    with pytest.raises(KeyboardInterrupt):
        go(tmp_path)
    undo()
    answers = next((tmp_path / "work/fake-results").iterdir()) / "answers.jsonl"
    answers.write_bytes(answers.read_bytes()[:-40])
    run = go(tmp_path)
    assert phases(run)["main"] == 12
    assert set(run.latest()) >= {q.id for q in SMALL}


def test_changed_driver_refuses_resume(tmp_path):
    go(tmp_path, trial_only=True)
    with pytest.raises(IdentityChanged, match="driver"):
        go(tmp_path, driver="2")


def test_trial_only_then_continue(tmp_path):
    run = go(tmp_path, trial_only=True)
    assert run.manifest["status"] == "trial_passed"
    assert phases(run) == {"trial": 26, "trial_repeat": 5}
    run = go(tmp_path)
    assert run.manifest["status"] == "complete"
    assert phases(run)["trial"] == 26


def check_16k(run):
    assert run.manifest["status"] == "complete"
    assert (run.manifest["fit"], run.manifest["context"]) == ("does_not_fit", 16384)
    assert run.manifest["fit_reason"]
    long = {r["id"]: r["score"]["failure"] for r in run.records() if r["phase"] == "long"}
    assert Counter(long.values()) == {None: 5, "too_long": 10}
    assert LONG_8K in {r["id"] for r in run.records()}


def test_shorter_real_context_is_used_as_it_is(tmp_path):
    run = go(tmp_path, {"report_ctx": 30000})
    m = run.manifest
    assert (m["status"], m["fit"], m["context"], m["real_context"]) == ("complete", "does_not_fit", 32768, 30000)
    assert "30000" in m["fit_reason"]
    long = {r["id"]: r["score"]["failure"] for r in run.records() if r["phase"] == "long"}
    assert Counter(long.values()) == {None: 10, "too_long": 5}
    assert LONG_26K not in {r["id"] for r in run.records()}


def test_the_14336_tokens_seen_on_the_real_card_are_enough(tmp_path):
    run = go(tmp_path, {"report_ctx": 14336})
    m = run.manifest
    assert (m["status"], m["fit"], m["real_context"]) == ("complete", "does_not_fit", 14336)
    assert Counter(r["score"]["failure"] for r in run.records() if r["phase"] == "long") == {None: 5, "too_long": 10}


def test_restart_asks_for_the_context_the_engine_gave_first(tmp_path):
    go(tmp_path, {"report_ctx": 30000}, trial_only=True)
    run = go(tmp_path)  # this time the engine could give more
    assert run.manifest["status"] == "complete"
    assert {s["real_context"] for s in run.manifest["sessions"]} == {30000}


def test_shorter_context_is_no_verdict_while_other_programs_use_the_card(tmp_path):
    engine = make_engine("neutrino-2", LOCKS, tmp_path, fake_plan={"report_ctx": 30000})
    run = run_model(tmp_path, "neutrino-2", engine, ScriptedReader([2 * GIB], [0]), mock=True)
    assert run.manifest["status"] == "trial_failed"
    assert "other programs" in run.manifest["reason"]


def test_start_failure_falls_back_to_16k(tmp_path):
    check_16k(go(tmp_path, {"refuse_ctx": [32768]}))


def test_crash_on_26k_prompt_falls_back_to_16k(tmp_path):
    check_16k(go(tmp_path, {LONG_26K: "crash"}))


def test_16k_choice_is_kept_after_a_resume(tmp_path):
    go(tmp_path, {"refuse_ctx": [32768]}, trial_only=True)
    check_16k(go(tmp_path))


@pytest.mark.parametrize(
    "plan", [{"refuse_ctx": [32768, 16384]}, {LONG_26K: "crash", LONG_8K: "crash"}, {"report_ctx": 8192}]
)
def test_fails_at_both_sizes_is_does_not_run(tmp_path, plan):
    run = go(tmp_path, plan)
    assert run.manifest["status"] == "does_not_run"
    assert run.manifest["fit"] == "does_not_fit"
    assert phases(run)["main"] == 0


def test_spill_continues_at_32k(tmp_path):
    run = go(tmp_path, shared=SPILL_BYTES + 1)
    m = run.manifest
    assert (m["status"], m["fit"], m["context"]) == ("complete", "spills", 32768)


def test_unmeasured_spill_is_not_called_a_spill(tmp_path):
    assert go(tmp_path, shared=None).manifest["fit"] == "fits"


def test_wrong_trial_answers_still_pass(tmp_path):
    maths = {q.id: "wrong" for q in load_part("trial") if q.part == "trial_math"}
    assert go(tmp_path, maths, trial_only=True).manifest["status"] == "trial_passed"


def test_unreadable_tool_calls_fail_trial_before_main(tmp_path):
    run = go(tmp_path, {q.id: "broken_tool" for q in load_part("trial") if q.part == "tool_call"})
    assert run.manifest["status"] == "trial_failed"
    assert "tool" in run.manifest["reason"]
    assert phases(run)["main"] == 0


def test_crashing_trial_question_fails_the_trial(tmp_path):
    broken = next(q.id for q in load_part("trial"))
    run = go(tmp_path, {broken: "crash"})
    assert run.manifest["status"] == "trial_failed"
    assert broken in run.manifest["reason"]


def test_one_crash_is_retried_and_counted(tmp_path, monkeypatch):
    real, failed = runner.ask, []

    def ask(base_url, q, settings):
        if q.id == SMALL[3].id and not failed:
            failed.append(q.id)
            return real(base_url, q, settings).__class__(error="connection")
        return real(base_url, q, settings)

    monkeypatch.setattr(runner, "ask", ask)
    run = go(tmp_path)
    assert run.manifest["status"] == "complete"
    assert run.manifest["restarts"] == 1
    assert run.latest()[SMALL[3].id]["score"]["correct"]
    assert phases(run)["main"] == 12


def test_question_that_always_crashes_is_recorded_as_engine_error(tmp_path):
    run = go(tmp_path, {SMALL[2].id: "crash"})
    assert run.manifest["status"] == "complete"
    assert run.latest()[SMALL[2].id]["score"] == {"correct": False, "failure": "engine_error"}


def test_five_failures_stop_then_did_not_finish(tmp_path):
    plan = {q.id: "crash" for q in SMALL[4:]}
    run = go(tmp_path, plan)
    assert run.manifest["status"] == "stopped"
    assert [r["id"] for r in run.records() if r["phase"] == "main"] == [q.id for q in SMALL[:9]]
    run = go(tmp_path, plan)
    assert run.manifest["status"] == "did_not_finish"
    second = [r["id"] for r in run.records() if r["phase"] == "main" and r["attempt"] == 2]
    assert second == [q.id for q in SMALL[4:9]]


def test_second_attempt_can_finish(tmp_path):
    go(tmp_path, {q.id: "crash" for q in SMALL[4:]})
    run = go(tmp_path)
    assert run.manifest["status"] == "complete"
    assert all(run.latest()[q.id]["score"]["correct"] for q in SMALL)


def test_too_long_is_an_answer_not_an_engine_error(tmp_path):
    run = go(tmp_path, {q.id: "too_long" for q in SMALL})
    assert run.manifest["status"] == "complete"
    assert run.manifest["restarts"] == 0


def test_projection_and_trial_score_are_printed(tmp_path, capsys):
    go(tmp_path, trial_only=True)
    out = capsys.readouterr().out
    assert "20 of 20" in out
    assert "estimate" in out


def test_busy_gpu_gives_a_warning(tmp_path, capsys):
    reader = ScriptedReader([2 * GIB], [0])
    engine = make_engine("neutrino-2", LOCKS, tmp_path, fake_plan={})
    run_model(tmp_path, "neutrino-2", engine, reader, mock=True, trial_only=True)
    assert "2.0 GB" in capsys.readouterr().out


def test_saved_files_hide_user_and_folder(tmp_path, monkeypatch):
    import getpass
    import platform

    home = tmp_path / "Zephyrine"
    root = home / "bench"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(getpass, "getuser", lambda: "Zephyrine")
    monkeypatch.setattr(platform, "node", lambda: "QUILLBOX")
    engine = make_engine("neutrino-2", LOCKS, root, fake_plan={"refuse_ctx": [32768]})
    engine.env["PYTHONPATH"] = str(root)
    real = engine.command
    engine.command = lambda ctx, port: real(ctx, port) if ctx == 16384 else [
        real(ctx, port)[0], "-c", f"raise SystemExit({str(root)!r} + ' out of memory on QUILLBOX')"
    ]  # fmt: skip
    run = run_model(root, "neutrino-2", engine, ScriptedReader([GIB], [0]), mock=True, trial_only=True)
    assert "<repo> out of memory on <computer>" in run.manifest["fit_reason"]
    for path in run.path.iterdir():
        text = path.read_text(encoding="utf-8").lower()
        assert not [w for w in ("zephyrine", "quillbox", json.dumps(str(tmp_path))[1:-1].lower()) if w in text]


def test_restart_with_a_smaller_context_is_an_engine_error(tmp_path):
    go(tmp_path, trial_only=True)
    run = go(tmp_path, {"report_ctx": 20000})
    assert run.manifest["status"] == "stopped"
    assert "20000" in run.records()[-1]["reply"]["error"]


def test_peaks_ignore_the_failed_first_try_and_damaged_lines(tmp_path):
    run = go(tmp_path, trial_only=True)
    csv = "time_s,used_bytes,shared_bytes\n10.00,900,800\n20.00,500,\n21.00,600,7\n22.00,7\n23.0"
    (run.path / "memory.csv").write_text(csv, encoding="utf-8")
    run.manifest["measured_from"] = 15
    assert runner.memory_peaks(run) == (600, 7)


def test_start_failure_without_memory_evidence_is_not_a_result(tmp_path):
    engine = make_engine("neutrino-2", LOCKS, tmp_path, fake_plan={})
    engine.command = lambda ctx, port: ["engines/missing.exe"]
    run = run_model(tmp_path, "neutrino-2", engine, ScriptedReader([0], [0]), mock=True)
    assert run.manifest["status"] == "trial_failed"
    assert "missing.exe" in run.manifest["reason"]
    assert "fit" not in run.manifest


@pytest.mark.parametrize("problem", [{"refuse_ctx": [32768]}, {LONG_26K: "crash"}])
def test_no_fit_verdict_while_other_programs_use_the_card(tmp_path, problem):
    engine = make_engine("neutrino-2", LOCKS, tmp_path, fake_plan=problem)
    run = run_model(tmp_path, "neutrino-2", engine, ScriptedReader([2 * GIB], [0]), mock=True)
    assert run.manifest["status"] == "trial_failed"
    assert "other programs" in run.manifest["reason"]


def test_no_spill_verdict_while_other_programs_use_the_card(tmp_path):
    # Like a real card, take long enough over the long prompt for a memory reading to happen while it answers.
    engine = make_engine("neutrino-2", LOCKS, tmp_path, fake_plan={LONG_26K: "slow"})
    reader = ScriptedReader([2 * GIB], [SPILL_BYTES + 1])
    run = run_model(tmp_path, "neutrino-2", engine, reader, mock=True)
    assert run.manifest["status"] == "trial_failed"
    assert "other programs" in run.manifest["reason"]


def test_failing_speed_prompts_do_not_end_the_run(tmp_path):
    run = go(tmp_path, {q.id: "crash" for q in load_part("speed")})
    assert run.manifest["status"] == "complete"
    assert phases(run)["main"] == 12


def test_failed_trial_mentions_the_other_model(tmp_path, capsys):
    go(tmp_path, {q.id: "broken_tool" for q in load_part("trial") if q.part == "tool_call"})
    assert "-Model bonsai-2.5" in capsys.readouterr().out


def test_engine_messages_at_start_are_saved(tmp_path):
    line = f"[neutrino-2] the experts of 2 of 24 layers stay in system memory, {tmp_path}"
    run = go(tmp_path, {"startup_log": [line]}, trial_only=True)
    (session,) = run.manifest["sessions"]
    assert "the experts of 2 of 24 layers stay in system memory" in session["startup_log"][0]
    assert str(tmp_path) not in json.dumps(session)


def test_ram_used_only_while_loading_is_not_counted(tmp_path):
    engine = make_engine("bonsai-2.5", LOCKS, tmp_path, fake_plan={"default": "correct"})
    reader = ScriptedReader([GIB // 2], [0])
    loading = []
    reader.shared_bytes = lambda pids: 6 * GIB if loading else 100
    real = engine.start

    def slow_start(ctx):
        loading.append(True)
        info = real(ctx)
        time.sleep(0.2)  # long enough for several readings
        loading.clear()
        return info

    engine.start = slow_start
    run = run_model(tmp_path, "bonsai-2.5", engine, reader, mock=True)
    assert runner.memory_peaks(run)[1] == 100
    assert run.manifest["fit"] == "fits"
