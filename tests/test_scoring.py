import json

import pytest

from eightgig_bench.models import Question, Reply, Score, ToolCall
from eightgig_bench.scoring import score

OK = Score(True, None)


def letter_question(gold="C", options=10):
    return Question("q", 1, "reasoning", [], gold=gold, meta={"options": options})


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Answer: C", OK),
        ("Because of that.\n**Answer: C**", OK),
        ("Answer: (c)", OK),
        ("Answer: C.", OK),
        ("Answer: A\nWait, no.\nAnswer: C", OK),
        ("The answer is probably C", Score(False, "no_answer")),
        ("Answer: Copper", Score(False, "no_answer")),
        ("Final Answer: C", OK),
        ("**Final Answer: C**", OK),
        ("Answer: C. Paris", OK),
        ("Answer: (C) Paris", OK),
        ("**Answer: C.** Paris", OK),
        ("Answer: B. Rome\nAnswer: C. Paris", OK),
        ("Answer: I think it is Paris", Score(False, "no_answer")),
        ("Answer: C or D", Score(False, "no_answer")),
        ("Answer: B", Score(False, "wrong")),
        ("", Score(False, "no_answer")),
    ],
)
def test_letters(content, expected):
    assert score(letter_question(), Reply(content=content, finish_reason="stop")) == expected


def test_limit_without_answer_is_limit():
    assert score(letter_question(), Reply(finish_reason="length")) == Score(False, "limit")


def test_answer_given_before_the_limit_still_counts():
    assert score(letter_question(), Reply(content="Answer: C\nAlso", finish_reason="length")) == OK


def test_answer_only_in_thinking_does_not_count():
    reply = Reply(reasoning="Answer: C", finish_reason="stop")
    assert score(letter_question(), reply) == Score(False, "no_answer")


def test_letter_beyond_options_is_no_answer():
    reply = Reply(content="Answer: J", finish_reason="stop")
    assert score(letter_question(options=4), reply) == Score(False, "no_answer")


@pytest.mark.parametrize("content", ["Answer: 1,234", "Answer: $1234.00", "**Answer: 1234**", "Answer: 1234."])
def test_trial_maths(content):
    q = Question("m", 1, "trial_math", [], gold="1234")
    assert score(q, Reply(content=content, finish_reason="stop")) == OK


def test_trial_maths_wrong_and_missing():
    q = Question("m", 1, "trial_math", [], gold="-5")
    assert score(q, Reply(content="Answer: -5", finish_reason="stop")) == OK
    assert score(q, Reply(content="Answer: 5", finish_reason="stop")).failure == "wrong"
    assert score(q, Reply(content="It is five", finish_reason="stop")).failure == "no_answer"


def test_long_context():
    q = Question("l", 1, "long", [], gold="482913")
    assert score(q, Reply(content="The code is 482913.", finish_reason="stop")) == OK
    assert score(q, Reply(content="The code is 482914.", finish_reason="stop")) == Score(False, "not_found")
    assert score(q, Reply(content="", finish_reason="length")) == Score(False, "limit")
    assert score(q, Reply(content="1482913", finish_reason="stop")) == Score(False, "not_found")


def test_engine_faults():
    assert score(letter_question(), Reply(content="Answer: C", error="connection")).failure == "engine_error"
    assert score(letter_question(), Reply(error="context_length")).failure == "too_long"


GOLD = {
    "uber_ride": {
        "loc": ["221B Baker Street, Berkeley, CA, USA"],
        "type": ["plus"],
        "time": [600],
        "note": ["", "x"],
    }
}
GOOD = {"loc": "221b baker street berkeley CA USA", "type": "Plus", "time": 600}


def call(args, name="uber_ride", gold=None):
    raw = args if isinstance(args, str) else json.dumps(args)
    q = Question("t", 1, "tool_call", [], tools=[], gold=gold or GOLD)
    return score(q, Reply(tool_calls=[ToolCall(name, raw)], finish_reason="tool_calls"))


@pytest.mark.parametrize(
    ("args", "failure"),
    [
        (GOOD, None),
        (GOOD | {"note": "X"}, None),
        (GOOD | {"time": 600.0}, None),
        (GOOD | {"time": 601}, "wrong_arguments"),
        (GOOD | {"time": "600"}, "wrong_arguments"),
        ({"loc": GOOD["loc"], "type": "plus"}, "wrong_arguments"),
        (GOOD | {"tip": 1}, "wrong_arguments"),
        ('{"loc": ', "invalid_json"),
        ("[1]", "invalid_json"),
    ],
)
def test_tool_arguments(args, failure):
    assert call(args) == Score(failure is None, failure)


def test_wrong_function():
    assert call(GOOD, name="uber_eats").failure == "wrong_function"


def test_true_is_not_the_number_one():
    assert call({"n": True}, "f", {"f": {"n": [1]}}).failure == "wrong_arguments"
    assert call({"n": 1}, "f", {"f": {"n": [True]}}).failure == "wrong_arguments"
    assert call({"n": True}, "f", {"f": {"n": [True]}}) == OK


def test_lists_compare_in_order():
    gold = {"f": {"items": [["Red", "blue"]]}}
    assert call({"items": ["red", "Blue"]}, "f", gold) == OK
    assert call({"items": ["blue", "red"]}, "f", gold).failure == "wrong_arguments"
    assert call({"items": ["red"]}, "f", gold).failure == "wrong_arguments"


def test_nested_objects():
    gold = {"f": {"where": [{"city": ["Hanoi", "Ha Noi"], "zip": ["", 10000]}]}}
    assert call({"where": {"city": "ha noi"}}, "f", gold) == OK
    assert call({"where": {"city": "Hue"}}, "f", gold).failure == "wrong_arguments"
    assert call({"where": {"city": "Hanoi", "street": "x"}}, "f", gold).failure == "wrong_arguments"


def test_list_of_objects():
    gold = {"f": {"orders": [[{"food": ["Pho"], "n": [1]}, {"food": ["Bun"], "n": [2]}]]}}
    assert call({"orders": [{"food": "pho", "n": 1}, {"food": "bun", "n": 2}]}, "f", gold) == OK
    assert call({"orders": [{"food": "pho", "n": 1}, {"food": "bun", "n": 3}]}, "f", gold).failure == "wrong_arguments"


def test_function_without_arguments():
    assert call({}, "f", {"f": {}}) == OK
    assert call("", "f", {"f": {}}) == OK


def test_missing_and_extra_calls():
    q = Question("t", 1, "tool_call", [], tools=[], gold=GOLD)
    good = ToolCall("uber_ride", json.dumps(GOOD))
    assert score(q, Reply(content="Sure!", finish_reason="stop")).failure == "missing_call"
    assert score(q, Reply(finish_reason="length")).failure == "limit"
    assert score(q, Reply(tool_calls=[good, good], finish_reason="tool_calls")).failure == "unneeded_call"


def test_call_cut_off_by_limit_is_limit():
    q = Question("t", 1, "tool_call", [], tools=[], gold=GOLD)
    cut = Reply(tool_calls=[ToolCall("uber_ride", '{"loc": "22')], finish_reason="length")
    assert score(q, cut).failure == "limit"


def test_no_call_needed():
    q = Question("t", 1, "tool_none", [], tools=[])
    made = Reply(tool_calls=[ToolCall("f", "{}")], finish_reason="tool_calls")
    assert score(q, Reply(content="I cannot do that.", finish_reason="stop")) == OK
    assert score(q, made).failure == "unneeded_call"
    assert score(q, Reply(finish_reason="length")).failure == "limit"
    assert score(q, Reply(finish_reason="stop")).failure == "no_answer"
