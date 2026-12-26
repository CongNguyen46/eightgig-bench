import json
import time
from dataclasses import replace

import httpx

from eightgig_bench.client import ask
from eightgig_bench.repetition import has_repetition
from eightgig_bench.scoring import score
from eightgig_bench.testset import load_part

MAIN = load_part("main")
LETTER = next(q for q in MAIN if q.part == "reasoning")
TOOL = next(q for q in MAIN if q.part == "tool_call")
NONE = next(q for q in MAIN if q.part == "tool_none")


def test_correct_reply(fake_engine):
    reply = ask(fake_engine({"default": "correct"}), LETTER, {})
    assert reply.error is None
    assert score(LETTER, reply).correct
    assert reply.reasoning
    assert reply.finish_reason == "stop"
    assert reply.prompt_tokens > 0 and reply.completion_tokens > 1
    assert reply.ttft_s > 0 and reply.gen_s > 0


def test_tool_arguments_joined_from_fragments(fake_engine):
    reply = ask(fake_engine({"default": "correct"}), TOOL, {})
    assert len(reply.tool_calls) == 1
    assert isinstance(json.loads(reply.tool_calls[0].arguments), dict)
    assert score(TOOL, reply).correct


def test_no_call(fake_engine):
    assert score(NONE, ask(fake_engine({"default": "correct"}), NONE, {})).correct


def test_scripted_failures(fake_engine):
    url = fake_engine({"default": "correct", LETTER.id: "wrong", TOOL.id: "broken_tool", NONE.id: "wrong"})
    assert score(LETTER, ask(url, LETTER, {})).failure == "wrong"
    assert score(TOOL, ask(url, TOOL, {})).failure == "invalid_json"
    assert score(NONE, ask(url, NONE, {})).failure == "unneeded_call"


def test_limit(fake_engine):
    reply = ask(fake_engine({"default": "limit"}), LETTER, {})
    assert reply.finish_reason == "length"
    assert reply.error is None
    assert score(LETTER, reply).failure == "limit"


def test_repeat(fake_engine):
    assert has_repetition(ask(fake_engine({"default": "repeat"}), LETTER, {}).reasoning)


def test_crash_mid_answer(fake_engine):
    url = fake_engine({"default": "crash"})
    reply = ask(url, LETTER, {})
    assert reply.error == "connection"
    assert reply.reasoning  # what arrived before the crash is kept
    assert ask(url, LETTER, {}).error == "connection"  # nothing is listening any more


def test_too_long(fake_engine):
    assert ask(fake_engine({"default": "too_long"}), LETTER, {}).error == "context_length"


def test_silence_times_out(fake_engine):
    assert ask(fake_engine({"default": "slow"}), LETTER, {}, timeout_s=0.3).error == "timeout"


def test_vietnamese_and_emoji_text_survive_streaming(fake_engine):
    text = "Đáp án là phở 🍜"
    url = fake_engine({"default": "correct", "content": text})
    assert ask(url, LETTER, {}).content == text


def test_request_contents(fake_engine):
    url = fake_engine({"default": "correct"})
    ask(url, TOOL, {"temperature": 0.6, "thinking_budget": 4096})
    sent = httpx.get(url + "/last_request").json()
    assert sent["seed"] == 20261226 + TOOL.number
    assert sent["max_tokens"] == 6144
    assert sent["temperature"] == 0.6 and sent["thinking_budget"] == 4096
    assert sent["messages"] == TOOL.messages and sent["tools"] == TOOL.tools
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}


def test_question_without_tools_sends_none(fake_engine):
    url = fake_engine({"default": "correct"})
    ask(url, LETTER, {"max_tokens": 512})
    sent = httpx.get(url + "/last_request").json()
    assert "tools" not in sent
    assert sent["max_tokens"] == 512


def test_unknown_question_is_answered(fake_engine):
    q = replace(LETTER, id="x", messages=[{"role": "user", "content": "Something else"}])
    assert ask(fake_engine({"default": "correct"}), q, {}).error is None


def test_reported_context(fake_engine):
    url = fake_engine({"default": "correct"}, ctx=16384)
    assert httpx.get(url + "/health").json()["max_seq"] == 16384
    assert httpx.get(url + "/props").json()["default_generation_settings"]["n_ctx"] == 16384


def test_crash_after_counts_requests(fake_engine):
    url = fake_engine({"default": "correct", "crash_after": 1})
    assert ask(url, LETTER, {}).error is None
    assert ask(url, LETTER, {}).error == "connection"




def test_setting_up_the_connection_is_not_timed(fake_engine, monkeypatch):
    real = httpx.Client

    def slow(**options):
        time.sleep(0.5)
        return real(**options)

    url = fake_engine({"default": "correct"})
    monkeypatch.setattr(httpx, "Client", slow)
    assert ask(url, LETTER, {}).ttft_s < 0.5


def test_engine_markers_are_kept(fake_engine):
    reply = ask(fake_engine({"default": "repeat"}), LETTER, {})
    assert reply.engine["fermion_stats"]["stopped_repetition"] is True
    assert "model" not in reply.engine
