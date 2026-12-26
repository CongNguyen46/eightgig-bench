"""A scripted stand-in for a real engine, so everything can be tested without a GPU.

The plan maps question ids to behaviours: correct, wrong, limit, repeat, broken_tool, crash, slow, too_long.
"default" covers the rest. "crash_after": N ends the process at request N + 1. "content" fixes the visible text.
"refuse_ctx": [N] fails to start at those context sizes. "report_ctx": N claims a different real size.
"startup_log": [lines] prints them while starting.
Its answers come from the answer key. They are not results.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .models import Question
from .testset import DATA, load_part

PARTS = ("main", "trial", "speed", "long-neutrino-2", "long-bonsai-2.5")
LOOP = "I should check the build again now. "


def _plain(options):
    """The simplest value the answer key accepts."""
    if isinstance(options, dict):
        return {k: _plain(v[0] if isinstance(v, list) else v) for k, v in options.items() if "" not in _as_list(v)}
    if isinstance(options, list):
        return [_plain(v) for v in options]
    return options


def _as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def ideal(q: Question) -> tuple[str, tuple[str, str] | None]:
    """Visible text and optional tool call that score as correct."""
    if q.part in ("reasoning", "trial_math"):
        return f"Answer: {q.gold}", None
    if q.part == "long":
        return f"The access code is {q.gold}.", None
    if q.part == "tool_call":
        ((name, params),) = q.gold.items()
        return "", (name, json.dumps(_plain(params), ensure_ascii=False))
    return "None of the tools fit this request, so I will answer in words.", None


def wrong(q: Question) -> tuple[str, tuple[str, str] | None]:
    if q.part == "reasoning":
        return f"Answer: {'B' if q.gold == 'A' else 'A'}", None
    if q.part == "tool_none":
        return "", (q.tools[0]["function"]["name"], "{}")
    if q.part == "tool_call":
        return "I would rather not.", None
    return "Answer: 0.5", None


class Script:
    def __init__(self, plan: dict, ctx: int):
        self.plan = plan
        self.ctx = ctx
        self.questions = {q.messages[-1]["content"]: q for part in PARTS for q in load_part(part, DATA)}
        self.requests = 0
        self.last_request: dict = {}

    def behaviour(self, q: Question | None) -> str:
        return self.plan.get(q.id if q else "", self.plan.get("default", "correct"))


def _pieces(text: str) -> list[str]:
    return re.findall(r"\s*\S+|\s+$", text)


class Handler(BaseHTTPRequestHandler):
    script: Script

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "max_seq": self.script.ctx, "kv_mode": "compact"})
        elif self.path == "/props":
            self._json(200, {"default_generation_settings": {"n_ctx": self.script.ctx}})
        elif self.path == "/last_request":
            self._json(200, self.script.last_request)
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        script = self.script
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        script.last_request = body
        script.requests += 1
        q = script.questions.get(body["messages"][-1]["content"])
        behaviour = script.behaviour(q)
        if script.requests > script.plan.get("crash_after", float("inf")):
            behaviour = "crash"
        if behaviour == "too_long":
            message = f"This model's maximum context length is {script.ctx} tokens."
            self._json(400, {"error": {"message": message, "code": "context_length_exceeded"}})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self._answer(q, body, behaviour)

    def _answer(self, q: Question | None, body: dict, behaviour: str):
        tokens = 0
        thinking = LOOP * 6 if behaviour == "repeat" else "Let me think about this step by step."
        for piece in _pieces(thinking):
            self._delta({"reasoning_content": piece})
            tokens += 1
        if behaviour == "crash":
            self.wfile.flush()
            os._exit(1)
        if behaviour == "slow":
            time.sleep(2)
        text, call = ("Fine.", None) if q is None else (wrong(q) if behaviour == "wrong" else ideal(q))
        text = self.script.plan.get("content", text)
        if behaviour == "limit":
            text, call = "", None
        if behaviour == "broken_tool":
            text, call = "", (call[0] if call else "unknown", '{"broken": ')
        for piece in _pieces(text):
            self._delta({"content": piece})
            tokens += 1
        if call:
            name, arguments = call
            self._delta({"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": name, "arguments": ""}}]})
            for i in range(0, len(arguments), 7):
                self._delta({"tool_calls": [{"index": 0, "function": {"arguments": arguments[i : i + 7]}}]})
                tokens += 1
        finish = "length" if behaviour == "limit" else "tool_calls" if call else "stop"
        stats = {"stopped_repetition": behaviour == "repeat"}
        self._send({"model": "fake", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "fermion_stats": stats})
        used = body["max_tokens"] if behaviour == "limit" else tokens
        prompt = len(json.dumps(body["messages"])) // 4
        self._send({"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": used}})
        self.wfile.write(b"data: [DONE]\n\n")

    def _delta(self, delta: dict):
        self._send({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})

    def _send(self, chunk: dict):
        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
        self.wfile.flush()

    def _json(self, status: int, data: dict):
        raw = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--ctx", type=int, default=32768)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if args.ctx in plan.get("refuse_ctx", []):
        raise SystemExit("fake: out of memory while loading")
    for line in plan.get("startup_log", []):
        print(line)
    Handler.script = Script(plan, plan.get("report_ctx", args.ctx))
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
