import json
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from eightgig_bench.client import request_body
from eightgig_bench.fake_engine import ideal, wrong
from eightgig_bench.locks import HashMismatch
from eightgig_bench.models import Reply, ToolCall
from eightgig_bench.report import MockResultError, render, summarise, update_readme
from eightgig_bench.store import Run
from eightgig_bench.testset import load_part, testset_hash

MAIN = load_part("main")
REASONING = [q for q in MAIN if q.part == "reasoning"]
TOOLS = [q for q in MAIN if q.part != "reasoning"]
GIB = 1024**3
MIB = 1024**2
README = "# x\n\n<!-- results:start -->\nold\n<!-- results:end -->\n\nend\n"


def reply_for(q, how):
    if isinstance(how, Reply):
        return how
    text, call = (ideal if how == "correct" else wrong)(q)
    return Reply(content=text, reasoning="Hm.", tool_calls=[ToolCall(*call)] if call else [], finish_reason="stop",
                 prompt_tokens=10, completion_tokens=101, ttft_s=0.5, gen_s=5.0)  # fmt: skip


def save(root, model="neutrino-2", status="complete", answers=None, tag="v1-freeze", mock=False, shared=0, count=300, **m):
    """A finished run made by hand. `answers` maps question ids to "wrong" or a Reply."""
    identity = {
        "freeze_tag": tag, "commit": "c" * 40, "testset_sha256": testset_hash(), "driver": "591.0", "gpu": "RTX 5060",
        "engine_version": f"{model} engine 1", "system": "Windows 10.0.26200",
    }  # fmt: skip
    run = Run.create(root, model, identity, mock)
    if mock:  # as if someone copied it into the public folder
        (root / "results").mkdir(exist_ok=True)
        run.path = run.path.rename(root / "results" / run.path.name)
    answers = answers or {}

    def add(q, phase, how, **extra):
        reply = reply_for(q, how)
        run.append({"id": q.id, "number": q.number, "part": q.part, "phase": phase, "attempt": 1, "context": 32768, **extra,
                    "request": request_body(q, {}), "reply": asdict(reply), "score": None})  # fmt: skip

    for q in MAIN[:count]:
        add(q, "main", answers.get(q.id, "correct"))
    if count == 300:
        for q in load_part(f"long-{model}"):
            if not q.meta["trial"]:
                add(q, "long", answers.get(q.id, "correct"))
    for n in (1, 2, 3):
        for q in load_part("speed"):
            add(q, "speed", Reply(content="x", finish_reason="length", completion_tokens=101, ttft_s=0.5, gen_s=4.0 + n), round=n)
    cell = "" if shared is None else shared
    (run.path / "memory.csv").write_text(f"time_s,used_bytes,shared_bytes\n1.00,{7 * GIB},{cell}\n", encoding="utf-8")
    facts = {"idle_bytes": GIB // 2, "fit": "fits", "context": 32768, "real_context": 32768, "cache": "compact",
             "restarts": 1, "repeat": {"asked": 5, "matched": 4}}  # fmt: skip
    run.set_status(status, **(facts | m))
    return run


@pytest.fixture
def root(tmp_path):
    (tmp_path / "README.md").write_text(README, encoding="utf-8")
    return tmp_path


def table(root):
    update_readme(root)
    return (root / "README.md").read_text(encoding="utf-8")


def row(text, name):
    line = next(line for line in text.splitlines() if line.startswith(f"| {name}"))
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_summary_counts(root):
    answers = {q.id: "wrong" for q in REASONING[:57]} | {TOOLS[0].id: "wrong"}
    s = summarise(save(root, answers=answers))
    assert (s["reasoning"]["correct"], s["reasoning"]["total"]) == (139, 196)
    assert (s["tools"]["correct"], s["tools"]["total"]) == (103, 104)
    assert (s["long"]["correct"], s["long"]["total"]) == (15, 15)
    assert s["speed"]["tokens_per_s"] == {"median": 16.67, "low": 14.29, "high": 20.0}
    assert s["speed"]["first_token_s"]["median"] == 0.5
    assert s["memory"] == {"idle_bytes": GIB // 2, "peak_bytes": 7 * GIB, "shared_peak_bytes": 0}


def test_row_shows_percent_count_and_range(root):
    save(root, answers={q.id: "wrong" for q in REASONING[:57]})
    cells = row(table(root), "Neutrino-2")
    assert cells[1:4] == ["fits", "71% (139/196; 64–77%)", "100% (104/104; 96–100%)"]
    assert cells[4:6] == ["0% (0/300)", "0% (0/300)"]
    assert cells[6] == "7.0 GiB (0.5 before start, 6.5 added)"
    assert cells[7:] == ["0 MiB", "32,768", "15/15", "16.7 (14.3–20.0)"]


def test_missing_model_shows_not_run(root):
    save(root)
    assert row(table(root), "Bonsai 2.5 27B")[1:] == ["not run"] * 10


def test_no_runs_says_no_results_yet(root):
    assert table(root) == README.replace("old", "No results yet")


@pytest.mark.parametrize("status", ["running", "trial_passed", "trial_failed", "stopped"])
def test_unpublished_states_are_not_results(root, status):
    save(root, status=status, count=3)
    assert "No results yet" in table(root)


def test_mock_run_is_refused(root):
    save(root, mock=True)
    with pytest.raises(MockResultError):
        update_readme(root)
    assert (root / "README.md").read_text(encoding="utf-8") == README


def test_mock_table_needs_permission(root):
    summary = summarise(save(root, mock=True))
    with pytest.raises(MockResultError):
        render([summary])
    assert "FAKE RESULTS, NOT A BENCHMARK" in render([summary], allow_mock=True)


def test_rebuild_is_byte_identical(root):
    run = save(root)
    save(root, "bonsai-2.5")
    first = table(root)
    summary = (run.path / "summary.json").read_bytes()
    assert table(root) == first
    assert (run.path / "summary.json").read_bytes() == summary
    assert b"\r" not in (root / "README.md").read_bytes() + summary


def test_failures_stay_in_the_total(root):
    crashed = Reply(error="connection")
    s = summarise(save(root, answers={q.id: crashed for q in REASONING[:10]}))
    assert (s["reasoning"]["correct"], s["reasoning"]["total"]) == (186, 196)
    assert s["reasoning"]["failures"] == {"engine_error": 10}


def test_unfinished_and_repetition_cover_all_300(root):
    looped = Reply(reasoning="I should check the build again now. " * 5, finish_reason="length")
    text = table_with(root, {q.id: looped for q in [*REASONING[:20], *TOOLS[:10]]})
    assert row(text, "Neutrino-2")[4:6] == ["10% (30/300)", "10% (30/300)"]


def table_with(root, answers):
    save(root, answers=answers)
    return table(root)


def test_did_not_finish_shows_no_accuracy(root):
    save(root, status="did_not_finish", count=40, answers={MAIN[39].id: Reply(error="connection")})
    cells = row(table(root), "Neutrino-2")
    assert cells[2] == "did not finish: 39 of 300 answered"
    assert cells[3:6] == ["–"] * 3 and cells[9] == "–"
    assert not any("%" in c for c in cells)
    assert "did better" not in table(root)


def test_did_not_finish_before_any_question(root):
    save(root, status="did_not_finish", count=0)
    assert row(table(root), "Neutrino-2")[2] == "did not finish: 0 of 300 answered"


def test_does_not_run(root):
    save(root, status="does_not_run", count=0, fit="does_not_fit", fit_reason="out of memory")
    text = table(root)
    assert row(text, "Neutrino-2")[1:3] == ["does not fit", "does not run"]
    assert "out of memory" in text


def both(root, only_first, only_second):
    save(root, answers={q.id: "wrong" for q in REASONING[:only_second]})
    save(root, "bonsai-2.5", answers={q.id: "wrong" for q in REASONING[20 : 20 + only_first]})
    return table(root)


def test_no_winner_when_p_is_high(root):
    text = both(root, 5, 5)
    assert "Reasoning: no clear difference (p = 1.000" in text
    assert "Tools: no clear difference" in text
    assert "did better" not in text


def test_clear_difference_names_leader(root):
    text = both(root, 1, 9)
    assert "Reasoning: Bonsai 2.5 27B did better (p = 0.021" in text


def test_no_comparison_with_one_model(root):
    save(root)
    assert "clear difference" not in table(root)


def test_runs_from_different_freezes_are_not_mixed(root):
    save(root, tag="v1-freeze-2")
    save(root, "bonsai-2.5", tag="v1-freeze-10")
    text = table(root)
    assert row(text, "Neutrino-2")[1] == "not run"
    assert row(text, "Bonsai 2.5 27B")[1] == "fits"
    assert "v1-freeze-10" in text


def test_different_context_is_visible(root):
    save(root, fit="does_not_fit", context=16384, real_context=16384, fit_reason="no memory")
    cells = row(table(root), "Neutrino-2")
    assert cells[1] == "does not fit; run at 16,384 tokens"
    assert cells[8] == "16,384"


def test_shared_memory_none_shows_not_measured(root):
    save(root, shared=None)
    assert row(table(root), "Neutrino-2")[7] == "not measured"


def test_changed_saved_answer_changes_score(root):
    run = save(root)
    path = run.path / "answers.jsonl"
    lines = path.read_text(encoding="utf-8").split("\n")
    i = next(i for i, line in enumerate(lines) if json.loads(line)["part"] == "reasoning")
    record = json.loads(lines[i])
    record["reply"]["content"] = "I do not know."
    lines[i] = json.dumps(record)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    s = summarise(Run.open(run.path))
    assert s["reasoning"]["correct"] == 195
    assert s["reasoning"]["failures"] == {"no_answer": 1}


def test_other_test_set_is_refused(root):
    run = save(root)
    run.manifest["identity"]["testset_sha256"] = "0" * 64
    with pytest.raises(HashMismatch):
        summarise(run)


def test_complete_run_with_missing_answers_is_refused(root):
    with pytest.raises(ValueError, match="290 of 300"):
        summarise(save(root, count=290))


def test_notes_and_links(root):
    run = save(root)
    (root / "results" / ("abandoned-" + run.path.name)).mkdir()
    text = table(root)
    assert "Speed and memory describe the model and its engine together. Both vendors' speed-up add-ons were off." in text
    assert "Fermion's engine watches for repetition and stops it." in text
    assert "It is not an official BFCL score." in text
    assert "Both models used medium reasoning effort. Bonsai's own default is a higher setting." in text
    assert "fills in missing required tool arguments" in text
    assert f"](results/{run.path.name}/)" in text
    assert "1 restart" in text
    assert "4 of 5 repeated questions gave identical text" in text
    assert "Runs set aside before finishing: 1" in text


def test_readme_without_markers_is_an_error(root):
    (root / "README.md").write_text("# x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="results:start"):
        update_readme(root)


def test_repo_readme_has_no_results_yet():
    text = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    block = text.split("<!-- results:start -->")[1].split("<!-- results:end -->")[0].strip()
    runs = [p for p in (Path(__file__).parents[1] / "results").glob("[0-9]*")]
    assert runs or block == "No results yet"


def test_engine_interventions_are_counted(root):
    stats = {"fermion_stats": {"stopped_repetition": True, "tool_args_repairs": 2, "tool_loop_cuts": 1}}
    helped = Reply(content="x", finish_reason="stop", engine=stats)
    text = table_with(root, {q.id: helped for q in MAIN[:3]})
    assert "engine stopped repetition in 3 of 300 answers, filled in tool arguments in 3 and cut repeated tool calls in 3" in text


def test_engine_without_markers_says_nothing_about_them(root):
    save(root, "bonsai-2.5")
    assert "engine stopped repetition in" not in table(root)


FERMION_LINE = "[neutrino-2] RTX 5060: the experts of {} of 24 layers stay in system memory to fit GPU memory (same output, slower decode)."


def sessions(*starts):
    return [{"real_context": ctx, "startup_log": log} for ctx, log in starts]


def test_part_of_the_model_in_normal_ram_is_shown(root):
    save(root, sessions=sessions((32768, ["loading", FERMION_LINE.format(2)])))
    assert "- Neutrino-2: the engine kept the experts of 2 of 24 layers in normal RAM to fit the card." in table(root)


def test_highest_number_of_layers_in_normal_ram_is_shown(root):
    starts = (32768, [FERMION_LINE.format(2)]), (32768, [FERMION_LINE.format(3)]), (16384, [FERMION_LINE.format(9)])
    save(root, sessions=sessions(*starts))  # the last start was at a context the result does not use
    assert "the experts of up to 3 of 24 layers in normal RAM" in table(root)


def test_layers_llama_cpp_left_in_normal_ram_are_shown(root):
    save(root, "bonsai-2.5", sessions=sessions((32768, ["load_tensors: offloaded 40/65 layers to GPU"])))
    assert "- Bonsai 2.5 27B: the engine kept 25 of 65 layers in normal RAM to fit the card." in table(root)


@pytest.mark.parametrize("log", [["load_tensors: offloaded 65/65 layers to GPU"], ["ready"], []])
def test_whole_model_on_the_card_needs_no_note(root, log):
    save(root, "bonsai-2.5", sessions=sessions((32768, log)))
    assert "in normal RAM to fit" not in table(root)


def test_ram_column_does_not_claim_to_know_the_cause(root):
    save(root, "bonsai-2.5", fit="spills", shared=950 * 1024**2, sessions=sessions((32768, [])))
    text = table(root)
    assert "Normal RAM used by the card" in text
    assert row(text, "Bonsai 2.5 27B")[1] == "runs, partly in normal RAM"
    assert row(text, "Bonsai 2.5 27B")[7] == "950 MiB"
    assert "while the model was answering" in text
    assert "spill" not in text.lower()


def with_log(root, starts, rows, **facts):
    """A finished run with this memory log. Each start is the second at which its engine was ready."""
    ready = [{"started_at": iso(t), "real_context": 32768, "startup_log": []} for t in starts]
    run = save(root, sessions=ready, **facts)
    lines = "".join(f"{t:.2f},{used},\n" for t, used in rows)
    (run.path / "memory.csv").write_text("time_s,used_bytes,shared_bytes\n" + lines, encoding="utf-8")
    return run


def iso(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def test_memory_before_start_comes_from_the_start_with_the_peak(root):
    """An abandoned first start had other programs open. Its figure must not be used for a later start."""
    rows = [(100, 1200 * MIB), (101, 1300 * MIB)]
    rows += [(400, 880 * MIB), *((t, 5 * GIB) for t in range(401, 430)), (430, 7 * GIB)]
    rows += [(900, 700 * MIB), *((t, 5 * GIB) for t in range(901, 930)), (930, 6 * GIB)]
    with_log(root, [105, 420, 920], rows, idle_bytes=1200 * MIB, measured_from=400.5)
    assert row(table(root), "Neutrino-2")[6] == "7.0 GiB (0.9 before start, 6.1 added)"
    assert summarise(newest(root))["memory"]["idle_bytes"] == 880 * MIB


def test_a_gap_while_the_engine_runs_is_not_a_start(root):
    rows = [(100, 800 * MIB), *((t, 6 * GIB) for t in range(101, 130)), (300, 6 * GIB), (301, 7 * GIB)]
    with_log(root, [120], rows, idle_bytes=900 * MIB, measured_from=100.5)
    assert summarise(newest(root))["memory"]["idle_bytes"] == 800 * MIB


def test_without_a_start_in_the_log_the_saved_figure_is_used(root):
    with_log(root, [], [(100, 7 * GIB)], idle_bytes=900 * MIB)
    assert summarise(newest(root))["memory"]["idle_bytes"] == 900 * MIB


def newest(root):
    return Run.all(root, "neutrino-2")[-1]
