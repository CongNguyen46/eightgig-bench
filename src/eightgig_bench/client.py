"""Sends one question to a local OpenAI-style server and records the streamed reply."""

from __future__ import annotations

import json
import time

import httpx

from .models import Question, Reply, ToolCall

SEED = 20261226
MAX_TOKENS = 6144
STANDARD_FIELDS = {"id", "object", "created", "model", "choices", "usage", "system_fingerprint", "service_tier"}


def request_body(q: Question, settings: dict) -> dict:
    body = {
        "messages": q.messages,
        "max_tokens": MAX_TOKENS,
        "seed": SEED + q.number,
        "stream": True,
        "stream_options": {"include_usage": True},
        **settings,
    }
    if q.tools:
        body["tools"] = q.tools
    return body


def ask(base_url: str, q: Question, settings: dict, timeout_s: float = 600) -> Reply:
    """Engine faults come back in Reply.error, with whatever text had arrived. timeout_s limits silence."""
    stream = _Stream()
    body = request_body(q, settings)
    # Plain http to this PC, so loading certificates (slow on Windows) is skipped.
    client = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10), trust_env=False, verify=False)
    started = time.perf_counter()
    error = None
    try:
        with (
            client,
            client.stream("POST", base_url + "/v1/chat/completions", json=body) as response,
        ):
            if response.status_code != 200:
                error = _http_error(response.status_code, response.read().decode("utf-8", "replace"))
            else:
                for line in response.iter_lines():
                    if line.startswith("data:") and (data := line[5:].strip()) != "[DONE]":
                        stream.add(json.loads(data), time.perf_counter())
                error = stream.error or (None if stream.finish_reason else "connection")
    except httpx.TimeoutException:
        error = "timeout"
    except (httpx.HTTPError, json.JSONDecodeError):
        error = "connection"
    return stream.reply(started, error)


def _http_error(status: int, body: str) -> str:
    text = body.lower()
    if status == 400 and ("context length" in text or "context size" in text or "context_length" in text):
        return "context_length"
    return f"http {status}: {body[:300]}"


class _Stream:
    def __init__(self):
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, list[str]] = {}
        self.finish_reason: str | None = None
        self.usage: dict = {}
        self.error: str | None = None
        self.engine: dict = {}
        self.first: float | None = None
        self.last: float | None = None

    def add(self, chunk: dict, now: float) -> None:
        if chunk.get("error"):
            self.error = f"stream: {json.dumps(chunk['error'], ensure_ascii=False)[:300]}"
            return
        self.usage = chunk.get("usage") or self.usage
        self.engine |= {k: v for k, v in chunk.items() if k not in STANDARD_FIELDS}
        for choice in chunk.get("choices") or []:
            self.engine |= {k: v for k, v in choice.items() if k.startswith("fermion_")}
            self.finish_reason = choice.get("finish_reason") or self.finish_reason
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
            thinking = delta.get("reasoning_content") or ""
            calls = delta.get("tool_calls") or []
            if text or thinking or calls:
                self.first = self.first or now
                self.last = now
            self.content.append(text)
            self.reasoning.append(thinking)
            for call in calls:
                parts = self.calls.setdefault(call.get("index", 0), ["", ""])
                function = call.get("function") or {}
                parts[0] += function.get("name") or ""
                parts[1] += function.get("arguments") or ""

    def reply(self, started: float, error: str | None) -> Reply:
        return Reply(
            content="".join(self.content),
            reasoning="".join(self.reasoning),
            tool_calls=[ToolCall(*self.calls[i]) for i in sorted(self.calls)],
            finish_reason=self.finish_reason,
            prompt_tokens=self.usage.get("prompt_tokens"),
            completion_tokens=self.usage.get("completion_tokens"),
            ttft_s=None if self.first is None else self.first - started,
            gen_s=None if self.first is None else self.last - self.first,
            error=error,
            engine=self.engine,
        )
