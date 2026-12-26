"""Turn one saved reply into right, wrong and the kind of failure.

Only the visible answer is read, never the thinking. Needs no GPU or engine.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .models import Question, Reply, Score

# "Answer: C", also with "Final" before it, or with the option's text after "C." or "C)".
_LETTER = re.compile(
    r"^\W*(?:final\W+)?answer\W*([A-J])(?:\W*|[*_]*[.)][*_]*[ \t].*)$", re.IGNORECASE | re.MULTILINE
)
_NUMBER = re.compile(r"^\W*?answer[^\w\-]*(-?[^\w\-]*\d[\d,]*(?:\.\d+)?)\W*$", re.IGNORECASE | re.MULTILINE)
_IGNORED = re.compile(r"[\s,./\-_*^'\"]")


def score(q: Question, r: Reply) -> Score:
    if r.error == "context_length":
        return _fail("too_long")
    if r.error:
        return _fail("engine_error")
    if q.part == "reasoning":
        return _score_letter(q, r)
    if q.part == "trial_math":
        return _score_number(q, r)
    if q.part == "long":
        return _score_long(q, r)
    if q.part == "tool_call":
        return _score_call(q, r)
    if q.part == "tool_none":
        return _score_no_call(r)
    raise ValueError(f"part {q.part!r} is not scored")


def _fail(kind: str) -> Score:
    return Score(False, kind)


def _missing(r: Reply, otherwise: str = "no_answer") -> Score:
    return _fail("limit" if r.finish_reason == "length" else otherwise)


def _verdict(right: bool, failure: str) -> Score:
    return Score(True) if right else _fail(failure)


def _score_letter(q: Question, r: Reply) -> Score:
    letters = _LETTER.findall(r.content)
    if not letters:
        return _missing(r)
    letter = letters[-1].upper()
    if ord(letter) - ord("A") >= q.meta["options"]:
        return _missing(r)
    return _verdict(letter == q.gold, "wrong")


def _score_number(q: Question, r: Reply) -> Score:
    numbers = _NUMBER.findall(r.content)
    if not numbers:
        return _missing(r)
    found = float(re.sub(r"[^\d.\-]", "", numbers[-1]))
    return _verdict(found == float(q.gold), "wrong")


def _score_long(q: Question, r: Reply) -> Score:
    if re.search(rf"(?<!\d){re.escape(q.gold)}(?!\d)", r.content):
        return Score(True)
    return _missing(r, "not_found")


def _score_no_call(r: Reply) -> Score:
    if r.tool_calls:
        return _fail("unneeded_call")
    return Score(True) if r.content.strip() else _missing(r)


def _score_call(q: Question, r: Reply) -> Score:
    if not r.tool_calls:
        return _missing(r, "missing_call")
    if len(r.tool_calls) > 1:
        return _fail("unneeded_call")
    call = r.tool_calls[0]
    try:
        arguments = json.loads(call.arguments or "{}")
    except json.JSONDecodeError:
        return _missing(r, "invalid_json")
    if not isinstance(arguments, dict):
        return _fail("invalid_json")
    if call.name not in q.gold:
        return _fail("wrong_function")
    return _verdict(_fields_match(arguments, q.gold[call.name]), "wrong_arguments")


def _fields_match(given: dict, accepted: dict) -> bool:
    """Every value is an accepted one; "" among the accepted values means it may be left out."""
    if any(key not in accepted for key in given):
        return False
    return all(
        _accepted(given[key], options) if key in given else "" in options
        for key, options in accepted.items()
    )


def _accepted(value: Any, options: list) -> bool:
    return any(_same(value, option) for option in options)


def _same(value: Any, option: Any) -> bool:
    if isinstance(value, bool) or isinstance(option, bool):
        return value is option
    if isinstance(value, (int, float)) and isinstance(option, (int, float)):
        return value == option
    if isinstance(value, str) and isinstance(option, str):
        return _IGNORED.sub("", value).lower() == _IGNORED.sub("", option).lower()
    if isinstance(value, list) and isinstance(option, list):
        return len(value) == len(option) and all(map(_same, value, option))
    if isinstance(value, dict) and isinstance(option, dict):
        return _fields_match(value, {k: v if isinstance(v, list) else [v] for k, v in option.items()})
    return value is None and option is None
