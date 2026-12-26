import json
import shutil
from collections import Counter

import pytest

from eightgig_bench.locks import HashMismatch
from eightgig_bench.models import Reply, ToolCall
from eightgig_bench.scoring import score
from eightgig_bench.testset import DATA, load_part, testset_hash

LONG = ["long-neutrino-2", "long-bonsai-2.5"]


def test_counts():
    main = load_part("main")
    assert Counter(q.part for q in main) == {"reasoning": 196, "tool_call": 64, "tool_none": 40}
    subjects = Counter(q.meta["category"] for q in main if q.part == "reasoning")
    assert len(subjects) == 14 and set(subjects.values()) == {14}
    sources = Counter(q.id.rsplit("_", 1)[0] for q in main if q.part == "tool_call")
    assert sources == {"live_simple": 32, "live_multiple": 32}
    assert [q.number for q in main] == list(range(1, 301))
    assert len({q.id for q in main}) == 300


def test_trial_and_main_do_not_overlap():
    trial = load_part("trial")
    assert Counter(q.part for q in trial) == {"trial_math": 20, "tool_call": 3, "tool_none": 2}
    assert not {q.id for q in trial} & {q.id for q in load_part("main")}


def test_parts_are_mixed_so_a_stopped_run_has_some_of_each():
    first = Counter(q.part for q in load_part("main")[:60])
    assert all(first[p] >= 3 for p in ("reasoning", "tool_call", "tool_none"))


@pytest.mark.parametrize("name", LONG)
def test_long_prompts(name):
    questions = load_part(name)
    scored = [q for q in questions if not q.meta.get("trial")]
    assert Counter(q.meta["target"] for q in scored) == {8000: 5, 16000: 5, 26000: 5}
    assert sorted(q.meta["target"] for q in questions if q.meta.get("trial")) == [8000, 26000]
    for q in questions:
        text = q.messages[-1]["content"]
        assert text.count(q.gold) == 1
        assert text.count(q.meta["place"]) == 2  # the planted line and the question
        assert abs(q.meta["tokens"] - q.meta["target"]) <= q.meta["target"] * 0.01


def test_speed_prompts():
    assert len(load_part("speed")) == 5


def test_files_have_no_carriage_returns():
    files = [p for p in DATA.iterdir() if p.is_file()]
    assert files
    assert not [p.name for p in files if b"\r" in p.read_bytes()]


def test_windows_line_endings_are_caught(tmp_path):
    copy = tmp_path / "v1"
    shutil.copytree(DATA, copy)
    load_part("main", copy)
    (copy / "main.jsonl").write_bytes((copy / "main.jsonl").read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(HashMismatch, match="main.jsonl"):
        load_part("main", copy)


def test_testset_hash_is_stable():
    assert len(testset_hash()) == 64


def types_in(node):
    if isinstance(node, dict):
        if isinstance(node.get("type"), str):
            yield node["type"]
        for value in node.values():
            yield from types_in(value)
    elif isinstance(node, list):
        for value in node:
            yield from types_in(value)


def test_tools_use_the_openai_format():
    questions = [q for q in load_part("main") + load_part("trial") if q.tools]
    allowed = {"function", "object", "string", "integer", "number", "boolean", "array"}
    for q in questions:
        assert set(types_in(q.tools)) <= allowed, q.id
        for tool in q.tools:
            assert tool["type"] == "function"
            assert "." not in tool["function"]["name"]
        if q.part == "tool_call":
            assert set(q.gold) <= {t["function"]["name"] for t in q.tools}


def ideal(q):
    if q.part == "reasoning":
        return Reply(content=f"Answer: {q.gold}", finish_reason="stop")
    if q.part == "trial_math":
        return Reply(content=f"Answer: {q.gold}", finish_reason="stop")
    if q.part == "tool_none":
        return Reply(content="None of these tools can help.", finish_reason="stop")
    if q.part == "long":
        return Reply(content=q.gold, finish_reason="stop")
    ((name, params),) = q.gold.items()
    return Reply(tool_calls=[ToolCall(name, json.dumps(first_accepted(params)))], finish_reason="tool_calls")


def first_accepted(params):
    chosen = {}
    for key, options in params.items():
        options = options if isinstance(options, list) else [options]
        if "" in options:
            continue
        chosen[key] = plain(options[0])
    return chosen


def plain(value):
    if isinstance(value, dict):
        return first_accepted(value)
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


@pytest.mark.parametrize("name", ["main", "trial", *LONG])
def test_ideal_answers_score_correct(name):
    wrong = [q.id for q in load_part(name) if not score(q, ideal(q)).correct]
    assert wrong == []


def test_required_parameters_can_be_met():
    """A question nobody could answer correctly would only measure our own mistake."""
    for q in load_part("main"):
        if q.part != "tool_call":
            continue
        ((name, params),) = q.gold.items()
        tool = next(t["function"] for t in q.tools if t["function"]["name"] == name)
        assert set(params) <= set(tool["parameters"]["properties"]), q.id


def test_question_with_a_contradictory_answer_was_replaced():
    ids = [q.id for q in load_part("main")]
    assert "live_multiple_303-131-2" not in ids
    assert ids[45].startswith("live_multiple_")
