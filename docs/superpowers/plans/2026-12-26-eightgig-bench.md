# eightgig-bench v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command on an 8GB Windows PC tests Neutrino-2 or Bonsai 2.5 overnight and builds a results table in which every number traces to a saved answer.

**Architecture:** A small Python package talks to each vendor's local OpenAI-style server through one client. Scoring, statistics and the table work only from saved files, so they run without a GPU. A fake engine speaks the same API, and tests drive the real runner through it.

**Tech Stack:** Python 3.12, uv, httpx, psutil, nvidia-ml-py, pytest. Build-time only: pyarrow, tokenizers<1.0. PowerShell for the launcher. GitHub Actions for tests.

**Spec:** `docs/superpowers/specs/2026-12-26-eightgig-bench-design.md`. Read it with this plan.

## Global Constraints

- Never invent a benchmark number. Until a PC run exists the README says exactly `No results yet`.
- Fake results carry `"mock": true` and must never reach the README.
- Real runs: Windows only. Tests: Linux and Windows, no GPU, no network.
- Settings for both: context 32768, 4-bit cache, one request at a time, speculative decoding off, reasoning effort `medium`, thinking limit 4096, `max_tokens` 6144, seed `20261226 + question number` (numbered from 1 within each file).
- Neutrino-2 sampling: temperature 0.6, `top_p` not sent. Bonsai: temperature 1.0, top_p 0.95, top_k 20, min_p 0.
- All text files are written as UTF-8 with `\n` line endings on every system.
- Saved files never contain a user name, computer name or personal folder. The repo path is replaced by `<repo>`.
- Downloads, engines and logs go in `work/`, which git ignores.
- Our code is MIT. Dataset licences and sources are listed in `data/v1/SOURCES.md`.

## Review Focus

1. **Windows changes line endings on checkout**, so the test set hash fails on a clean clone. Files must stay byte-identical (Task 3).
2. **Windows blocks `.ps1` scripts by default**, so the one command fails on first use. The documented command must work on a fresh PC (Task 9).
3. **The repo sits in a folder with spaces or accented letters.** Engines must still start (Task 5).
4. **Power is lost mid-write**, leaving half a line in `answers.jsonl`. Resume must drop that line and ask the question again (Task 7).
5. **Ctrl+C or a crash leaves the engine holding GPU memory**, so the next start does not fit. The whole engine process tree must be stopped (Task 5).

## Files

| Path | Responsibility |
|---|---|
| `src/eightgig_bench/models.py` | Shared data types |
| `src/eightgig_bench/locks.py` | Reads pinned versions, checks hashes |
| `src/eightgig_bench/stats.py` | Wilson range, McNemar test |
| `src/eightgig_bench/scoring.py` | One reply in, right/wrong and failure type out |
| `src/eightgig_bench/repetition.py` | The repetition rule |
| `src/eightgig_bench/testset.py` | Loads and verifies committed questions |
| `src/eightgig_bench/client.py` | One streamed request |
| `src/eightgig_bench/fake_engine.py` | Scripted server |
| `src/eightgig_bench/engines.py` | Start, check and stop engines |
| `src/eightgig_bench/install.py` | Downloads to `work/` |
| `src/eightgig_bench/monitor.py` | GPU memory |
| `src/eightgig_bench/store.py` | Results folder, manifest, resume |
| `src/eightgig_bench/runner.py` | Order of steps, fit check, trial, failure rules |
| `src/eightgig_bench/report.py` | `summary.json` and README table |
| `src/eightgig_bench/cli.py`, `run.ps1` | Commands |
| `tools/build_testset.py` | Builds `data/v1/` once |
| `locks/models.toml`, `engines/fermion/` | Pins; separate Python environment for Fermion |

---

### Task 1: Package, pins and statistics

**Files:** Create `pyproject.toml`, `uv.lock`, `.gitignore`, `.gitattributes`, `LICENSE`, `locks/models.toml`, `src/eightgig_bench/{__init__,models,locks,stats}.py`, `tests/test_locks.py`, `tests/test_stats.py`

**Interfaces — Produces:**
```python
# models.py (frozen dataclasses)
ToolCall(name: str, arguments: str)                 # arguments = raw JSON text
Question(id: str, number: int, part: str, messages: list[dict], tools: list[dict] | None, gold: Any, meta: dict)
    # part: "reasoning" | "tool_call" | "tool_none" | "long" | "trial_math" | "speed"
Reply(content: str, reasoning: str, tool_calls: list[ToolCall], finish_reason: str | None,
      prompt_tokens: int | None, completion_tokens: int | None, ttft_s: float | None, gen_s: float | None, error: str | None)
Score(correct: bool, failure: str | None)
# locks.py
FileLock(url: str, name: str, bytes: int, sha256: str)
ModelLock(key: str, title: str, engine: str, engine_version: str, weights: FileLock, engine_files: list[FileLock], sampling: dict)
load_locks(path: Path) -> dict[str, ModelLock];  sha256_file(path: Path) -> str
verify_file(path: Path, lock: FileLock) -> None     # raises HashMismatch
# stats.py
wilson(k: int, n: int) -> tuple[float, float]       # fractions, z = 1.96
mcnemar_exact(only_a: int, only_b: int) -> float    # two-sided
```

- [ ] **Step 1:** Create the package skeleton. `.gitattributes` is `* text=auto eol=lf` then `data/** -text`. `.gitignore` covers `work/`, `.venv/`, `__pycache__/`. Script entry: `eightgig-bench = "eightgig_bench.cli:main"`.
- [ ] **Step 2:** Write `locks/models.toml` with keys `neutrino-2` and `bonsai-2.5`. Copy weights, bytes, hashes and revisions from spec section 5; URLs are `https://huggingface.co/<repo>/resolve/<revision>/<file>`. Bonsai engine files, from `https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12397-30256a2/`:
  - `llama-prism-b12397-30256a2-bin-win-cuda-13.3-x64.zip`, 224702509 bytes, `204a94955d4c2b00248f5dc404556a0c83b879184d7ec5238b9e30706cd24eb0` (computed from the download on 2026-12-26)
  - `cudart-llama-bin-win-cuda-13.3-x64.zip`, 390970417 bytes, `1462a050eb4c684921ba51dcc4cc488a036674c3e73e9945ee705b854808d03e` (also confirmed from the download)

  Fermion's engine is pinned by `engines/fermion/uv.lock` (Task 5), so its `engine_files` is empty.
- [ ] **Step 3: Failing tests**
```python
def test_wilson_known_values():
    assert wilson(19, 20) == pytest.approx((0.764, 0.991), abs=0.001)
    assert wilson(0, 300)[0] == 0 and wilson(0, 300)[1] == pytest.approx(0.013, abs=0.001)
def test_mcnemar_known_values():
    assert mcnemar_exact(1, 9) == pytest.approx(0.021484, abs=1e-6)
    assert mcnemar_exact(5, 5) == 1.0 and mcnemar_exact(0, 0) == 1.0
def test_locks_match_spec():
    locks = load_locks(ROOT / "locks/models.toml")
    assert locks["neutrino-2"].weights.bytes == 4_795_427_584
    assert locks["bonsai-2.5"].weights.sha256.startswith("929560ec9d37")
def test_changed_file_is_refused(tmp_path):  # one byte differs from the lock
    with pytest.raises(HashMismatch): verify_file(changed, lock)
```
- [ ] **Step 4:** Run `uv run pytest -q`. Expected: import errors.
- [ ] **Step 5:** Implement. `sha256_file` reads in 8 MiB blocks.
- [ ] **Step 6:** Run `uv run pytest -q`. Expected: all pass. Commit `Add package, version pins and statistics`.

---

### Task 2: Scoring and the repetition rule

**Files:** Create `src/eightgig_bench/{scoring,repetition}.py`, `tests/test_scoring.py`, `tests/test_repetition.py`

**Interfaces — Consumes:** `Question`, `Reply`, `Score`, `ToolCall`. **Produces:**
```python
score(q: Question, r: Reply) -> Score
has_repetition(text: str) -> bool
```
Failure names: `engine_error`, `too_long`, `limit`, `no_answer`, `wrong`, `wrong_function`, `wrong_arguments`, `invalid_json`, `unneeded_call`, `missing_call`, `not_found`.

**Rules**
- Check `r.error` first (`"context_length"` → `too_long`, anything else → `engine_error`). A missing answer with `finish_reason == "length"` is `limit`; otherwise `no_answer` (or `missing_call` for tools). Only `content` is read, never `reasoning`.
- Letters: last line matching `(?im)^\W*answer\W*([A-J])\W*$`; a letter beyond the question's options is `no_answer`. `gold` is the letter.
- Trial maths: last `Answer: <number>` line, ignoring `$`, commas and a trailing `.0`. Long context: `gold` appears in `content`.
- Tool calls: exactly one call. `gold` is `{function: {parameter: [accepted values]}}`. `""` among accepted values means the parameter may be left out. An unknown parameter is `wrong_arguments`. Strings compare lower-case with spaces and `, . / - _ * ^ ' "` removed. An integer may stand for a float; a boolean never stands for a number. Lists compare in order; nested objects apply the same rule per key.
- Repetition: words are `\w+`, lower-case. True when one 6-word sequence occurs at least 4 times without overlap, first start to last end within 120 words.

- [ ] **Step 1: Failing tests.** One parametrised case per line:
```python
# letters (options A-J)
("Answer: C", "C", True, None), ("**Answer: C**", "C", True, None), ("Answer: (c)", "C", True, None)
("Answer: A\n...\nAnswer: C", "C", True, None), ("The answer is probably C", "C", False, "no_answer")
("Answer: B", "C", False, "wrong"), ("", "C", False, "no_answer"), ("", "C", False, "limit")  # finish_reason="length"
def test_answer_only_in_thinking_does_not_count(): ...      # reasoning="Answer: C", content="" -> no_answer
def test_letter_beyond_options_is_no_answer(): ...          # 4 options, "Answer: J"
# tools, gold {"uber_ride": {"loc": ["221B Baker Street, Berkeley, CA, USA"], "type": ["plus"], "time": [600], "note": ["", "x"]}}
{"loc": "221b baker street berkeley CA USA", "type": "Plus", "time": 600}  -> correct
same with "time": 601 -> wrong_arguments;  "time" missing -> wrong_arguments;  extra "tip": 1 -> wrong_arguments
name "uber_eats" -> wrong_function;  arguments '{"loc": ' -> invalid_json;  no call -> missing_call;  two calls -> unneeded_call
def test_true_is_not_the_number_one(): ...                  # accepted [1], got true -> wrong_arguments
def test_call_when_none_needed(): ...                       # part "tool_none" -> unneeded_call; no call -> correct
# repetition
assert has_repetition("I should check the build again now. " * 4)
assert not has_repetition("I should check the build again now. " * 3)
assert not has_repetition("a " * 20)                        # only 3 non-overlapping copies
assert not has_repetition(four_copies_spread_over_400_words)
assert not has_repetition(NORMAL_PROSE) and not has_repetition(PYTHON_CODE) and not has_repetition(MATHS_WORKING)
```
The last three are ordinary samples of at least 200 words each, written into `tests/samples/`.
- [ ] **Step 2:** Run `uv run pytest tests/test_scoring.py tests/test_repetition.py -q`. Expected: import errors.
- [ ] **Step 3:** Implement both files.
- [ ] **Step 4:** Run again. Expected: all pass. Commit `Add scoring and repetition rule`.

---

### Task 3: The fixed test set

**Files:** Create `tools/build_testset.py`, `src/eightgig_bench/testset.py`, `data/v1/{main,trial,long-neutrino-2,long-bonsai-2.5,speed}.jsonl`, `data/v1/SHA256SUMS`, `data/v1/SOURCES.md`, `tests/test_testset.py`

**Interfaces — Produces:** `load_part(name: str, root: Path = DATA) -> list[Question]` (raises `HashMismatch`); `testset_hash(root: Path = DATA) -> str` (hash of `SHA256SUMS`).

**Sources** (repos and revisions in spec section 6)
- MMLU-Pro `data/test-00000-of-00001.parquet`, `0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8`
- GSM8K `main/test-00000-of-00001.parquet`, `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`
- BFCL `BFCL_v3_live_simple.json`, `BFCL_v3_live_multiple.json`, `BFCL_v3_irrelevance.json` and `possible_answer/` files for the first two; record their hashes in `SOURCES.md`.
- Tokenizers, for counting only: Neutrino-2's `tokenizer.json` from its pinned repo; Bonsai counted with `Qwen/Qwen3.8-27B` at `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (its stated base model).

**Selection**
- For each group, sort by source ID, drop anything over 8,000 tokens in either tokenizer (question plus tools), then take `random.Random("20261226:<group>").sample`. The group is the subject or BFCL file name.
- Order `main.jsonl` with `random.Random("20261226:order").shuffle`, so a stopped run has a mix of parts.
- Trial: 20 GSM8K, 2 `live_simple`, 1 `live_multiple`, 2 `irrelevance` (none in main), plus a 26K and an 8K generated prompt per model. The runner asks whichever long one fits, so 26 are asked.
- Tool schemas, at every depth: string `type` values `dict`→`object`, `float`→`number`, `tuple`→`array`; drop `any`. A parameter that is itself called `type` must survive. Dots in function names become underscores, in `gold` too.
- Long prompts: numbered invented log sentences from a fixed word list, with one line `The access code for <place> is <6 digits>.` at 10%, 30%, 50%, 70% or 90% of the way through, and a question asking for that code. Total length within 1% of 8,000, 16,000 or 26,000 tokens, saved as `meta["tokens"]`. Places in the filler never repeat the planted one.
- Speed: five fixed original prompts asking for about 400 words each.

**Prompt text for reasoning questions, exact:**
```
Answer this multiple choice question about {category}. Think it through, then end your reply with one line in exactly this form:
Answer: X
where X is the letter of the correct option.

{question}

A. {option}
B. {option}
```
Trial maths uses `Solve this problem. End your reply with one line in exactly this form:`, `Answer: N`, `where N is the final number.`, a blank line, then the question.

- [ ] **Step 1: Failing tests** against the committed files:
```python
def test_counts():
    main = load_part("main"); parts = Counter(q.part for q in main)
    assert parts == {"reasoning": 196, "tool_call": 64, "tool_none": 40}
    assert set(Counter(q.meta["category"] for q in main if q.part == "reasoning").values()) == {14}
    assert [q.number for q in main] == list(range(1, 301)) and len({q.id for q in main}) == 300
def test_trial_and_main_do_not_overlap(): ...
def test_files_have_no_carriage_returns(): ...              # b"\r" not in any file under data/v1
def test_windows_line_endings_are_caught(tmp_path): ...     # copy, change \n to \r\n -> HashMismatch
def test_parameter_named_type_survives_conversion(): ...    # {"type": {"type": "string"}} keeps the key
def test_long_prompts_contain_code_once(): ...
def test_gold_answers_score_correct(): ...                  # ideal reply built from gold -> score().correct for all 300
```
- [ ] **Step 2:** Run `uv run pytest tests/test_testset.py -q`. Expected: failures.
- [ ] **Step 3:** Write the builder and loader. The builder caches downloads in `work/`, checks source hashes and stops on a mismatch.
- [ ] **Step 4:** Run `uv run --group build python tools/build_testset.py`, then again. Expected: `git status` shows no change after the second run.
- [ ] **Step 5:** Run the tests. Expected: all pass. Read ten random questions by eye. Commit `Add fixed v1 test set`.

---

### Task 4: Client and fake engine

**Files:** Create `src/eightgig_bench/{client,fake_engine}.py`, `tests/test_client.py`, `tests/conftest.py`

**Interfaces — Produces:**
```python
ask(base_url: str, q: Question, settings: dict, timeout_s: float = 1800) -> Reply   # never raises for engine faults
# python -m eightgig_bench.fake_engine --port P --plan plan.json [--ctx 32768]
# plan: {"default": "correct", "<question id>": "<behaviour>", "crash_after": N | null}
fake_engine fixture (conftest): start(plan: dict, ctx: int = 32768) -> base_url
```
Behaviours: `correct`, `wrong`, `limit`, `repeat`, `broken_tool`, `crash`, `slow`, `too_long`. The fake finds the question by matching the last user message with the committed test set, streams `reasoning_content`, `content` and `tool_calls` deltas, then a usage chunk. `GET /health` returns `{"status": "ok", "max_seq": ctx, "kv_mode": "compact"}`; `GET /props` returns `{"default_generation_settings": {"n_ctx": ctx}}`.

`ask` posts to `/v1/chat/completions` with `stream: true`, `stream_options.include_usage: true`, `max_tokens`, `seed`, the settings and `tools` when present. `ttft_s` ends at the first non-empty delta of any kind; `gen_s` runs from there to the last. Tool-call fragments join by index. HTTP 400 mentioning context length gives `error="context_length"`. A stream that ends without a finish reason gives `error="connection"`. `timeout_s` limits silence between chunks.

- [ ] **Step 1: Failing tests**
```python
def test_correct_reply(fake_engine): ...        # content, reasoning, tokens, ttft_s > 0, error is None
def test_tool_arguments_joined_from_fragments(fake_engine): ...
def test_limit(fake_engine): ...                # finish_reason == "length"
def test_crash_mid_answer(fake_engine): ...     # error == "connection", partial text kept
def test_too_long(fake_engine): ...             # error == "context_length"
def test_vietnamese_and_emoji_text_survive_streaming(fake_engine): ...
def test_request_contents(fake_engine): ...     # GET /last_request: seed == 20261226 + number, max_tokens == 6144
```
- [ ] **Step 2:** Run `uv run pytest tests/test_client.py -q`. Expected: failures.
- [ ] **Step 3:** Implement both. The fake uses only the standard library.
- [ ] **Step 4:** Run again. Expected: all pass. Commit `Add client and fake engine`.

---

### Task 5: Engine control and downloads

**Files:** Create `src/eightgig_bench/{engines,install}.py`, `engines/fermion/{pyproject.toml,uv.lock}`, `tests/test_engines.py`, `tests/test_install.py`

**Interfaces — Produces:**
```python
class Engine(Protocol):
    key: str; sampling: dict
    def start(self, ctx: int) -> EngineInfo: ...    # raises EngineStartError(log_tail)
    def stop(self) -> None: ...
    @property
    def pids(self) -> list[int]: ...
EngineInfo(base_url: str, reported_ctx: int, reported_cache: str | None, command: list[str], load_s: float)
make_engine(key: str, locks: dict[str, ModelLock], root: Path, fake_plan: dict | None = None) -> Engine
install(key: str, locks: dict[str, ModelLock], root: Path) -> None
download(lock: FileLock, dest: Path) -> None        # resumes a .part file, verifies, renames
```

**Commands** (run with `cwd=work/`, relative paths, on a free port)
```
Fermion:  ../engines/fermion/.venv/Scripts/fermion.exe serve neutrino-2 --ctx {ctx} --kv compact --parallel 1 --no-spec --effort medium --port {port}
  env: FERMION_NEUTRINO2_MODEL=models/neutrino-2-server.weights HF_HUB_OFFLINE=1 COLLIDER_NO_PREFIX_CACHE=1 FERMION_NO_PREFIX_AUTOWARM=1
PrismML:  engines/prism/llama-server.exe -m models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf -c {ctx} -ngl 99 --fit off -fa on -ctk q4_0 -ctv q4_0 -np 1 --no-cache-prompt --cache-ram 0 --no-context-shift --jinja --reasoning-effort medium --reasoning-budget 4096 --no-ui --port {port}
```
Request settings: Fermion `{"reasoning_effort": "medium", "thinking_budget": 4096, "temperature": 0.6}`; PrismML `{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0}`. The reported context comes from `/health` `max_seq` (Fermion) or `/props` (PrismML). Wait up to 10 minutes for readiness; process exit fails at once. Output goes to `work/logs/`. `stop` ends the whole tree with psutil, waits 30 seconds, then kills it.

`engines/fermion/pyproject.toml`: Python `==3.12.*`, `fermion-research==0.3.37`, `torch` from an explicit index `https://download.pytorch.org/whl/cu128`, `environments` limited to `sys_platform == 'win32' and platform_machine == 'AMD64'`. A trial lock on 2026-12-26 resolved to `torch 2.11.0+cu128`; pin that. Locking needs `download.pytorch.org` and `download-r2.pytorch.org`. Confirm the locked cp312 Windows wheel hash is `398db5f7271fece9c2192f3a404af1753aa74c41b4f6a3652a10d4efeaf353c3`.

- [ ] **Step 1: Failing tests**
```python
def test_fermion_command(): ...      # exact list above for ctx=32768
def test_prism_command(): ...
def test_fake_starts_in_folder_with_spaces_and_accents(tmp_path): ...   # root = tmp_path / "Máy của tôi"
def test_stop_kills_children(tmp_path): ...     # engine that spawns a child; both gone after stop()
def test_stop_runs_on_keyboard_interrupt(): ...
def test_start_error_includes_log_tail(): ...
def test_download_resumes_and_verifies(tmp_path): ...    # local HTTP server; half a .part file present
def test_bad_hash_removes_file(tmp_path): ...   # HashMismatch, no final file left
def test_fermion_wheel_hash_in_lock(): ...
```
- [ ] **Step 2:** Run `uv run pytest tests/test_engines.py tests/test_install.py -q`. Expected: failures.
- [ ] **Step 3:** Implement. `install` unpacks both PrismML zips into `engines/prism/` and runs `uv sync --locked --project engines/fermion` for Fermion. Python and uv come from `run.ps1`.
- [ ] **Step 4:** Run `uv lock --project engines/fermion`, then the tests. Expected: all pass. Commit `Add engine control and verified downloads`.

---

### Task 6: Memory monitor

**Files:** Create `src/eightgig_bench/monitor.py`, `tests/test_monitor.py`

**Interfaces — Produces:**
```python
class GpuReader(Protocol):
    def used_bytes(self) -> int: ...
    def shared_bytes(self, pids: list[int]) -> int | None: ...   # None = not measured
    def describe(self) -> dict: ...                              # GPU name, total bytes, driver
NvmlReader(); ScriptedReader(used: list[int], shared: list[int | None])
Monitor(reader, pids: Callable[[], list[int]], csv_path: Path, interval_s: float = 0.25)  # context manager
Monitor.peak_used -> int;  Monitor.peak_shared -> int | None
SPILL_BYTES = 512 * 1024 * 1024
```
Shared memory uses the Windows counter `\GPU Process Memory(*)\Shared Usage` through `PdhAddEnglishCounterW` with ctypes, because counter names are translated on non-English Windows. Sum instances whose name contains `pid_<pid>_`, read every 5 seconds. Any PDH error returns `None`. A small amount of shared memory is normal, so "spills" means above 512 MiB; the raw peak is always saved and published.

- [ ] **Step 1: Failing tests**
```python
def test_peak_and_csv(tmp_path): ...            # used [1, 5, 3] GiB -> peak 5 GiB; CSV header time_s,used_bytes,shared_bytes
def test_unavailable_counter_is_none_not_zero(tmp_path): ...
def test_reader_error_does_not_stop_the_run(tmp_path): ...   # counted in Monitor.errors
def test_monitor_appends_when_resumed(tmp_path): ...
```
- [ ] **Step 2:** Run `uv run pytest tests/test_monitor.py -q`. Expected: failures.
- [ ] **Step 3:** Implement with a daemon thread.
- [ ] **Step 4:** Run again. Expected: all pass. Commit `Add GPU memory monitor`.

---

### Task 7: Results folder and runner

**Files:** Create `src/eightgig_bench/{store,runner}.py`, `tests/test_store.py`, `tests/test_runner.py`

**Interfaces — Produces:**
```python
Run.create(root: Path, model: str, identity: dict, mock: bool) -> Run
Run.find_unfinished(root: Path, model: str) -> Run | None
Run.check_identity(identity: dict) -> None          # raises IdentityChanged naming the field
Run.append(record: dict) -> None                    # one line, flush and fsync
Run.records() -> list[dict];  Run.latest() -> dict[str, dict]    # last record per question id
Run.manifest: dict;  Run.set_status(status: str, **extra) -> None
freeze_tag(root: Path) -> str                       # raises NotFrozen
run_model(root: Path, model: str, engine: Engine, reader: GpuReader, trial_only: bool = False, mock: bool = False) -> Run
```
Status: `running`, `trial_failed`, `trial_passed`, `stopped`, `complete`, `did_not_finish`, `does_not_run`. Fit: `fits`, `spills`, `does_not_fit`.
Identity: freeze tag and commit, test set hash, model and engine hashes, settings, GPU, driver, Windows build, runner and Python versions.
Record: `id, number, part, phase, attempt, request, reply, score, repetition, time`. Phases: `trial`, `trial_repeat`, `speed`, `main`, `long`.

**Rules the spec leaves to code**
- **Freeze:** use the newest tag matching `v1-freeze*`. Refuse if tracked or untracked files differ from it outside `results/`, `README.md` and `docs/`. No git or no tag gives a message saying what to do. Fake runs skip this.
- **Fit:** start at 32768. A start failure, a reported context below 32768, or an engine error on the 26K trial prompt means `does_not_fit`; restart at 16384 and use the 8K trial prompt. If that fails, or the reported context is below 14144 (8000 + 6144), the status is `does_not_run`. Peak shared memory over `SPILL_BYTES` means `spills` and the run continues.
- **Trial:** passes if all 26 replies have no error, at least one has thinking text, at least one of the 3 tool-call questions produced a parsable call, and memory was sampled. Then five maths questions are repeated, and the number of exact matches is saved. Any other failure is `trial_failed`: stop, print the reason, ask no main questions.
- **Speed:** one discarded warm-up, then 5 prompts × 3, `max_tokens` 512. Generation speed is `(completion_tokens - 1) / gen_s`.
- **Engine error:** restart, retry that question once, record the restart. After five questions in a row still fail: `stopped`. The next run is attempt 2 and starts at the first of those five. A second stop gives `did_not_finish`.
- **Room for the answer:** if a long prompt's stored token count plus 6144 is over the real context, record `too_long` without asking. Engines would otherwise accept it and cut the answer short.
- **`too_long`** is an answer, not an engine error: no restart, not counted towards the five.
- **Projection:** after the trial print estimated hours = 300 × mean trial seconds, labelled an estimate.
- Prevent sleep with `SetThreadExecutionState` on Windows. Warn if more than 1 GiB is in use before start.

- [ ] **Step 1: Failing tests**, driving `run_model` with the fake engine and `ScriptedReader` (small data folder: 12 main questions):
```python
def test_full_run_is_complete_and_marked_mock(): ...
def test_resume_asks_only_missing_questions(): ...          # interrupt after 5; no id asked twice
def test_half_written_last_line_is_dropped_and_asked_again(): ...
def test_changed_driver_refuses_resume(): ...               # IdentityChanged mentions "driver"
def test_low_reported_context_falls_back_to_16k(): ...      # does_not_fit, long prompts over 16K -> too_long
def test_crash_on_26k_prompt_falls_back_to_16k(): ...
def test_fails_at_both_sizes_is_does_not_run(): ...
def test_spill_continues_at_32k(): ...
def test_wrong_trial_answers_still_pass(): ...              # score never decides
def test_unreadable_tool_calls_fail_trial_before_main(): ...
def test_one_crash_is_retried_and_counted(): ...
def test_five_failures_stop_then_did_not_finish(): ...
def test_code_change_after_freeze_is_refused(tmp_git_repo): ...
def test_new_results_and_readme_do_not_break_freeze(tmp_git_repo): ...
def test_saved_files_hide_user_and_folder(): ...            # home, user name, host name absent from all files
```
- [ ] **Step 2:** Run `uv run pytest tests/test_store.py tests/test_runner.py -q`. Expected: failures.
- [ ] **Step 3:** Implement `store.py`, then `runner.py`.
- [ ] **Step 4:** Run again. Expected: all pass. Commit `Add resumable runner`.

---

### Task 8: Summary and table

**Files:** Create `src/eightgig_bench/report.py`, `tests/test_report.py`; modify `README.md`

**Interfaces — Produces:** `summarise(run: Run) -> dict` (re-scores saved replies); `render(summaries: list[dict]) -> str`; `update_readme(root: Path) -> None`, which replaces the text between `<!-- results:start -->` and `<!-- results:end -->`.

**Rules**
- Columns are those in spec section 10. Every percentage shows its count, for example `71% (139/196; 64–77%)`. "Unfinished" is the share of the 300 with failure `limit`. Repetition covers the same 300.
- Use only runs from the newest freeze tag, the latest one per model with status `complete`, `did_not_finish` or `does_not_run`. A model without one shows `not run`; with none at all the block is exactly `No results yet`.
- `did_not_finish` shows `did not finish: N of 300 answered` and no accuracy. `does_not_run` shows `does not run`.
- With two complete runs, add one sentence each for reasoning and tools, with the p-value: a named leader only if p < 0.05, otherwise `no clear difference`. Never combine the two parts.
- Below the table: versions, driver, freeze tag, restarts, repeat-match count, links to raw folders, and these fixed notes:
  - `Speed and memory describe the model and its engine together. Both vendors' speed-up add-ons were off.`
  - `Fermion's engine watches for repetition and stops it without saying so clearly in the reply. The repetition figure describes model and engine together.`
  - `The tool score uses a subset of BFCL questions. It is not an official BFCL score.`
  - `Both models used medium reasoning effort. Bonsai's own default is a higher setting.`

- [ ] **Step 1: Failing tests**
```python
def test_mock_run_is_refused(): ...                         # MockResultError, README unchanged
def test_no_runs_says_no_results_yet(): ...
def test_rebuild_is_byte_identical(): ...
def test_failures_stay_in_the_total(): ...                  # 10 engine errors: denominator still 196/104
def test_did_not_finish_shows_no_accuracy(): ...
def test_no_winner_when_p_is_high(): ...                    # 5 v 5 -> "no clear difference"
def test_clear_difference_names_leader(): ...               # 1 v 9 -> p = 0.021
def test_runs_from_different_freezes_are_not_mixed(): ...
def test_shared_memory_none_shows_not_measured(): ...
def test_changed_saved_answer_changes_score(): ...          # proves the summary is re-scored
```
- [ ] **Step 2:** Run `uv run pytest tests/test_report.py -q`. Expected: failures.
- [ ] **Step 3:** Implement, and put the markers with `No results yet` in the README.
- [ ] **Step 4:** Run again. Expected: all pass. Commit `Add results table`.

---

### Task 9: One command, CI and instructions

**Files:** Create `src/eightgig_bench/cli.py`, `run.ps1`, `.github/workflows/test.yml`, `tests/test_cli.py`; modify `README.md`

**Interfaces — Produces:** `eightgig-bench run [--model KEY] [--trial] [--fake] [--root PATH]`, `eightgig-bench report`. `run.ps1` switches: `-Model`, `-Trial`, `-Fake`.

- Without `--model`: an unfinished run first, otherwise `neutrino-2`, then `bonsai-2.5`, skipping models that already have a published outcome for this freeze. With none left, print that and rebuild the table.
- Checks before downloading: Windows, NVIDIA driver answers, 25 GB free, freeze tag. Each failure prints one plain sentence and the fix, and exits with code 2.
- `--fake` uses the fake engine and scripted memory, writes to `work/fake-results/`, prints its table with the heading `FAKE RESULTS, NOT A BENCHMARK`, and never touches `results/` or the README.
- The command in the README, which works under the default Windows script policy:
```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```
- `run.ps1` checks for `git` and `uv` (with install commands if missing), changes to its own folder, runs `uv sync --locked`, then the CLI, and returns its exit code.
- CI: `ubuntu-latest` and `windows-latest`, Python 3.12, `uv sync --locked`, `uv run pytest -q`. Windows also runs `powershell -ExecutionPolicy Bypass -File .\run.ps1 -Fake`. Actions are pinned by commit.
- README sections: what it answers, results block, how to run, what is measured, limits, how to check a number, licences. No claims about which model is better.

- [ ] **Step 1: Failing tests**
```python
def test_picks_next_unfinished_model(): ...
def test_missing_freeze_explains_and_exits_2(capsys): ...
def test_low_disk_explains_and_exits_2(capsys): ...
def test_fake_run_never_touches_results_or_readme(): ...
def test_fake_run_uses_all_300_questions(): ...
```
- [ ] **Step 2:** Run `uv run pytest tests/test_cli.py -q`. Expected: failures.
- [ ] **Step 3:** Implement the CLI, launcher, workflow and README.
- [ ] **Step 4:** Run `uv run pytest -q` and `uv run eightgig-bench run --fake`. Expected: all pass; the fake table prints; `git status` is clean.
- [ ] **Step 5:** Commit `Add one-command runner, CI and README`, push, and confirm both CI jobs pass.

---

### Task 10: Hand over to the PC

Needs the owner. Nothing here can be proved in the cloud.

- [ ] **Step 1:** Run the full test suite on the final commit and check the spec section by section.
- [ ] **Step 2:** Ask the owner to merge, and for permission to push the tag `v1-freeze` on the merged commit.
- [ ] **Step 3:** Give the owner the clone command and the README command with `-Trial` added, for a first check of both engines.
- [ ] **Step 4:** If the trial fails for a technical reason, fix it, record why in `docs/freeze-log.md`, and ask to tag `v1-freeze-2`. A low score is not a reason.
- [ ] **Step 5:** The owner runs the command on two nights, then commits `results/` and `README.md`.
