"""Scores saved answers again and builds the README table from them. Nothing here is typed by hand."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

from .client import MAX_TOKENS
from .locks import HashMismatch, load_locks
from .models import Question, Reply, ToolCall
from .repetition import has_repetition
from .runner import memory_before_start, memory_peaks
from .scoring import score
from .stats import mcnemar_exact, wilson
from .store import Run, freeze_number, results_dir
from .testset import load_part, testset_hash

PUBLISHED = ("complete", "did_not_finish", "does_not_run")
MODELS = ("neutrino-2", "bonsai-2.5")
TITLES = {k: m.title for k, m in load_locks(Path(__file__).parents[2] / "locks" / "models.toml").items()}
START, END = "<!-- results:start -->", "<!-- results:end -->"
COLUMNS = (
    "Model", "Fits at 32K?", "Reasoning (95% range)", "Tools (95% range)", "Unfinished", "Repetition",
    "Peak GPU memory", "Normal RAM used by the card", "Real context", "Long-context finds", "Tokens/s",
)  # fmt: skip
FIXED_NOTES = (
    "Speed and memory describe the model and its engine together. Both vendors' speed-up add-ons were off.",
    '"Normal RAM used by the card" is the most that Windows counted while the model was answering. It can include RAM the '
    "engine set aside on purpose and memory that Windows moved off a full card. The counter does not tell them apart. "
    '"Partly in normal RAM" means more than 512 MiB.',
    "Fermion's engine watches for repetition and stops it. "
    "The repetition figure describes model and engine together.",
    "Fermion's engine also fills in missing required tool arguments and stops repeated tool calls. "
    "Its tool score includes that help.",
    "The tool score uses a subset of BFCL questions. It is not an official BFCL score.",
    "Both models used medium reasoning effort. Bonsai's own default is a higher setting.",
    f"Unfinished means the {MAX_TOKENS:,}-token limit was reached with no final answer. "
    "Every failure stays in the total as not correct.",
)
FITS = {"fits": "fits", "spills": "runs, partly in normal RAM"}


class MockResultError(Exception):
    """Fake-engine results must never be published."""


def saved_reply(record: dict) -> Reply:
    reply = record["reply"]
    return Reply(**(reply | {"tool_calls": [ToolCall(**c) for c in reply["tool_calls"]]}))


def summarise(run: Run) -> dict:
    m = run.manifest
    if m["identity"]["testset_sha256"] != testset_hash():
        raise HashMismatch(f"{run.path.name} used a different test set")
    main = load_part("main")
    records = run.latest("main")
    answered = sum(r["reply"]["error"] in (None, "context_length") for r in records.values())
    summary = {
        "mock": m["mock"],
        "run": run.path.name,
        "model": m["model"],
        "status": m["status"],
        "fit": m.get("fit"),
        "fit_reason": m.get("fit_reason"),
        "context": m.get("context"),
        "real_context": m.get("real_context"),
        "in_ram": _in_normal_ram(m),
        "restarts": m["restarts"],
        "repeat": m.get("repeat"),
        "identity": m["identity"],
        "answered": answered,
        "questions": len(main),
        "memory": _memory(run),
        "speed": _speed(run),
    }
    if m["status"] != "complete":
        return summary
    if len(records) != len(main):
        raise ValueError(f"{run.path.name} is marked complete but has {len(records)} of {len(main)} answers")
    long = [q for q in load_part(f"long-{m['model']}") if not q.meta["trial"]]
    texts = [saved_reply(r) for r in records.values()]
    return summary | {
        "reasoning": _part([q for q in main if q.part == "reasoning"], records),
        "tools": _part([q for q in main if q.part != "reasoning"], records),
        "long": _part(long, run.latest("long")),
        "unfinished": sum(score(q, saved_reply(records[q.id])).failure == "limit" for q in main),
        "engine_help": _engine_help(texts),
        "repetition": sum(has_repetition(r.reasoning) or has_repetition(r.content) for r in texts),
    }


def _in_normal_ram(manifest: dict) -> str | None:
    """What the engine itself says it kept off the card, the most in any start this result used."""
    found = []
    for session in manifest.get("sessions", []):
        if session["real_context"] != manifest.get("real_context"):
            continue
        log = "\n".join(session.get("startup_log", []))
        if m := re.search(r"the experts of (\d+) of (\d+) layers stay in system memory", log):
            found.append((int(m[1]), int(m[2]), "the experts of "))
        elif m := re.search(r"offloaded (\d+)/(\d+) layers to GPU", log):
            found.append((int(m[2]) - int(m[1]), int(m[2]), ""))
        else:
            found.append((0, 0, ""))
    layers, total, what = max(found, default=(0, 0, ""))
    if not layers:
        return None
    upto = "up to " if len({f[0] for f in found}) > 1 else ""
    return f"{what}{upto}{layers} of {total} layers"


def _engine_help(replies: list[Reply]) -> dict | None:
    """In how many answers the engine says that it stepped in. None if it does not report this."""
    stats = [r.engine["fermion_stats"] for r in replies if "fermion_stats" in r.engine]
    if not stats:
        return None
    keys = ("stopped_repetition", "tool_args_repairs", "tool_loop_cuts")
    return {key: sum(bool(s.get(key)) for s in stats) for key in keys}


def _part(questions: list[Question], records: dict[str, dict]) -> dict:
    scores = {q.id: score(q, saved_reply(records[q.id])) for q in questions}
    correct = [id for id, s in scores.items() if s.correct]
    low, high = wilson(len(correct), len(questions))
    return {
        "correct": len(correct),
        "total": len(questions),
        "low": round(low, 4),
        "high": round(high, 4),
        "failures": dict(sorted(Counter(s.failure for s in scores.values() if s.failure).items())),
        "correct_ids": correct,
    }


def _memory(run: Run) -> dict:
    used, shared = memory_peaks(run)
    return {"idle_bytes": memory_before_start(run), "peak_bytes": used, "shared_peak_bytes": shared}


def _speed(run: Run) -> dict | None:
    replies = [r["reply"] for r in run.records() if r["phase"] == "speed" and not r["reply"]["error"]]
    timed = [r for r in replies if r["gen_s"] and (r["completion_tokens"] or 0) > 1]
    if not timed:
        return None
    return {
        "measurements": len(timed),
        "tokens_per_s": _spread([(r["completion_tokens"] - 1) / r["gen_s"] for r in timed]),
        "first_token_s": _spread([r["ttft_s"] for r in timed]),
    }


def _spread(values: list[float]) -> dict:
    return {"median": round(median(values), 2), "low": round(min(values), 2), "high": round(max(values), 2)}


# --- the table ---


def render(summaries: list[dict], allow_mock: bool = False) -> str:
    if not allow_mock and any(s["mock"] for s in summaries):
        raise MockResultError("Fake results cannot go in the public table.")
    if not summaries:
        return "No results yet"
    by_model = {s["model"]: s for s in summaries}
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(_row(m, by_model.get(m))) + " |" for m in MODELS]
    if any(s["mock"] for s in summaries):
        lines = ["**FAKE RESULTS, NOT A BENCHMARK**", "", *lines]
    lines += ["", *_comparison(by_model)]
    lines += [f"- {note}" for note in FIXED_NOTES]
    lines += [note for m in MODELS if m in by_model for note in _run_notes(by_model[m])]
    return "\n".join(lines)


def _row(model: str, s: dict | None) -> list[str]:
    title = TITLES[model]
    if s is None:
        return [title] + ["not run"] * (len(COLUMNS) - 1)
    run_at = "" if s["status"] == "does_not_run" else f"; run at {s['real_context']:,} tokens"
    fit = FITS.get(s["fit"], "does not fit" + run_at)
    if s["status"] == "does_not_run":
        return [title, fit, "does not run"] + ["–"] * (len(COLUMNS) - 3)
    memory, speed = s["memory"], s["speed"]
    machine = [
        "not measured" if memory["peak_bytes"] is None
        else f"{_gib(memory['peak_bytes'])} ({_gib(memory['idle_bytes'], '')} before start, "
        f"{_gib(memory['peak_bytes'] - memory['idle_bytes'], '')} added)",
        "not measured" if memory["shared_peak_bytes"] is None else f"{memory['shared_peak_bytes'] / 1024**2:,.0f} MiB",
        f"{s['real_context']:,}",
    ]  # fmt: skip
    rate = speed and speed["tokens_per_s"]
    pace = f"{rate['median']:.1f} ({rate['low']:.1f}–{rate['high']:.1f})" if rate else "not measured"
    if s["status"] == "did_not_finish":
        stopped = f"did not finish: {s['answered']} of {s['questions']} answered"
        return [title, fit, stopped, "–", "–", "–", *machine, "–", pace]
    n = s["questions"]
    return [
        title,
        fit,
        _accuracy(s["reasoning"]),
        _accuracy(s["tools"]),
        f"{s['unfinished'] / n:.0%} ({s['unfinished']}/{n})",
        f"{s['repetition'] / n:.0%} ({s['repetition']}/{n})",
        *machine,
        f"{s['long']['correct']}/{s['long']['total']}",
        pace,
    ]


def _accuracy(part: dict) -> str:
    share = part["correct"] / part["total"]
    return f"{share:.0%} ({part['correct']}/{part['total']}; {part['low'] * 100:.0f}–{part['high'] * 100:.0f}%)"


def _gib(value: int, unit: str = " GiB") -> str:
    return f"{value / 1024**3:.1f}{unit}"


def _comparison(by_model: dict[str, dict]) -> list[str]:
    if any(by_model.get(m, {}).get("status") != "complete" for m in MODELS):
        return []
    first, second = MODELS
    lines = []
    for key, name in (("reasoning", "Reasoning"), ("tools", "Tools")):
        a, b = (set(by_model[m][key]["correct_ids"]) for m in MODELS)
        only_a, only_b = len(a - b), len(b - a)
        p = mcnemar_exact(only_a, only_b)
        leader = TITLES[first if only_a > only_b else second]
        verdict = f"{leader} did better" if p < 0.05 else "no clear difference"
        shown = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        lines += [
            f"{name}: {verdict} ({shown}; only {TITLES[first]} was right on {only_a} questions, "
            f"only {TITLES[second]} on {only_b}).",
            "",
        ]
    return lines


def _run_notes(s: dict) -> list[str]:
    who, identity = TITLES[s["model"]], s["identity"]
    restarts = f"{s['restarts']} restart{'' if s['restarts'] == 1 else 's'} after engine errors"
    facts = [identity.get("engine_version"), identity.get("gpu"), f"driver {identity.get('driver')}",
             identity.get("system"), f"code {identity.get('freeze_tag')}", restarts]  # fmt: skip
    if s["repeat"]:
        facts.append(f"{s['repeat']['matched']} of {s['repeat']['asked']} repeated questions gave identical text")
    if s["speed"]:
        first = s["speed"]["first_token_s"]
        facts.append(f"first token after {first['median']:.1f} s ({first['low']:.1f}–{first['high']:.1f})")
    notes = [f"- {who}: {'; '.join(map(str, facts))}. [Raw answers](results/{s['run']}/)."]
    if help_given := s.get("engine_help"):
        notes.append(
            f"- {who}: the engine stopped repetition in {help_given['stopped_repetition']} of {s['questions']} answers, "
            f"filled in tool arguments in {help_given['tool_args_repairs']} and cut repeated tool calls in "
            f"{help_given['tool_loop_cuts']}."
        )
    if s["in_ram"]:
        notes.append(f"- {who}: the engine kept {s['in_ram']} in normal RAM to fit the card.")
    if s["fit_reason"]:
        reason = re.sub(r"\s+", " ", s["fit_reason"]).replace("|", "/").replace("<", "&lt;")
        notes.append(f"- {who} at 32K: {reason[:300]}")
    for key, name in (("reasoning", "reasoning"), ("tools", "tool")):
        if failures := s.get(key, {}).get("failures"):
            kinds = ", ".join(f"{kind.replace('_', ' ')} {n}" for kind, n in failures.items())
            notes.append(f"- {who} {name} questions not correct: {kinds}.")
    return notes


# --- the README ---


def published_runs(root: Path, mock: bool = False) -> list[Run]:
    """The latest finished run of each model, all from the newest freeze that has one."""
    runs = [r for m in MODELS for r in Run.all(root, m, mock) if r.manifest["status"] in PUBLISHED]
    if not mock and any(r.manifest["mock"] for r in runs):
        raise MockResultError("A fake run is in results/. Move it out.")
    newest = max((_freeze_number(r) for r in runs), default=None)
    latest = {r.manifest["model"]: r for r in runs if _freeze_number(r) == newest}
    return list(latest.values())


def _freeze_number(run: Run) -> int:
    return freeze_number(run.manifest["identity"].get("freeze_tag"))


def update_readme(root: Path) -> None:
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError(f"README.md needs one {START} and one {END}")
    summaries = []
    for run in published_runs(root):
        summary = summarise(run)
        write_summary(run, summary)
        summaries.append(summary)
    block = render(summaries)
    abandoned = len(list(results_dir(root).glob("abandoned-*")))
    if summaries and abandoned:
        block += f"\n- Runs set aside before finishing: {abandoned}. They are kept in `results/`."
    before, rest = text.split(START)
    after = rest.split(END)[1]
    readme.write_bytes(f"{before}{START}\n{block}\n{END}{after}".encode())


def write_summary(run: Run, summary: dict) -> None:
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (run.path / "summary.json").write_bytes(text.encode())
