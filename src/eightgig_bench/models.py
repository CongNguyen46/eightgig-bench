"""Data types shared by every part of the benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: str  # raw JSON text, exactly as the model wrote it


@dataclass(frozen=True)
class Question:
    id: str
    number: int  # position in its file, from 1; also sets the seed
    part: str  # reasoning | tool_call | tool_none | long | trial_math | speed
    messages: list[dict]
    tools: list[dict] | None = None
    gold: Any = None
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Reply:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ttft_s: float | None = None
    gen_s: float | None = None
    error: str | None = None
    engine: dict = field(default_factory=dict)  # extra facts only this engine reports


@dataclass(frozen=True)
class Score:
    correct: bool
    failure: str | None = None
