# eightgig-bench v1 design

Status: **approved by the owner on 2026-12-26.**
Date: 2026-12-26

This document contains no benchmark results of ours. Numbers are marked as vendor claims, other people's
reports, or planning estimates.

## 1. What it is and why

Companies that shrink large language models below 2 bits per weight mostly grade their own work. Someone with an
8GB graphics card cannot tell which model will work on their PC.

eightgig-bench runs one fixed set of questions on one real 8GB Windows PC and publishes what happened. The question
it answers is: **does this model hold up on an 8GB card?** That covers memory, answers that never finish,
repetition, broken tool calls, accuracy and speed.

The reader is an 8GB owner choosing what to download (our reading of the brief, not contradicted by the owner).

### What we checked on 2026-12-26

- [The review](https://www.pk-sharma.com/briefing/fermion-research-neutrino-2-keeps-98-8-percent-in-4-8-gb-baseline-is-4-07x-larger-not-11x)
  says every Neutrino-2 accuracy and speed figure is Fermion's own. We found no independent accuracy run with error
  bars.
- [The Neutrino-2 card](https://huggingface.co/FermionResearch/Neutrino-2) claims a 32K context on 8GB, using
  Fermion's 4-bit cache.
- [An RTX 3070 8GB user](https://huggingface.co/FermionResearch/Neutrino-2/discussions/15) got unparsable replies
  after about 20 calls. Fermion says version 0.3.37 fixes it.
- Fermion reports no repetition loops in 11,689 prompts.
  [A user](https://huggingface.co/FermionResearch/Neutrino-2/discussions/18) reports the same tool call 164 times in
  a row, on a Mac.
- The Fermion licence (section 3, item 5) allows publishing benchmark results. Bonsai 2.5 is Apache-2.0.
- [bonsai-27b-16gb-bench](https://github.com/Astezelex/bonsai-27b-16gb-bench) covers one older Bonsai model on a 16GB
  card. It has error bars and invites 8GB results. The 8GB Bonsai 2 repos we found checked quality with 9 and 12
  questions.
- Independent Neutrino-2 speed tests already exist, so "first" is not the selling point.

## 2. Goals, non-goals, anti-goals

**Goals**
- One command on the owner's PC produces the results table.
- Every number can be traced to a saved raw answer and re-scored without a GPU.
- Code and tests run on a machine with no GPU, using a fake engine.

**Not in v1**
- Majorana-1 (strong next candidate: it shares Neutrino-2's base model, but we have not confirmed a ready-made
  Windows build), other cards, AMD, Linux support for real runs, a website, images, coding tests, energy use, long
  agent sessions, and results sent in by others.

**It has failed if**
- any number is invented, or a fake-engine number appears in the public table;
- it names a winner when the difference could be chance;
- a model that crashes or runs out of memory quietly disappears from the table;
- settings are changed after seeing the scores.

## 3. Constraints

- Real runs: Windows, RTX 5060 8GB, 32GB RAM. Development and CI: Linux, no GPU.
- Budget chosen by the owner: about 300 questions and one night per model.
- One engine per model, with the version pinned.

## 4. Approaches considered

**Engines**

| Option | Trade-off |
|---|---|
| **Each vendor's own engine (chosen by the owner)** | Covers two vendors. Speed and memory describe model and engine together. |
| Strictly one engine | Simpler, but only Bonsai fits. The Neutrino-2 file for standard llama.cpp is 18.65 GB. |

**Test runner**

| Option | Trade-off |
|---|---|
| **Small custom Python runner (chosen by the owner)** | Direct control of memory logging, loops, resuming and the fake engine. We write and test the scoring. |
| Wrap EvalScope | Familiar scoring, but a large dependency not checked on Windows, and we still write the parts that matter most. |
| Extend bonsai-27b-16gb-bench | Has statistics already, but was run on Linux with shell scripts and expects servers to be started by hand. |

**Run length:** one night per model, chosen by the owner over one evening and one full day.

## 5. Models and engines

| | Neutrino-2 | Ternary Bonsai 2.5 27B |
|---|---|---|
| File | `neutrino-2-server.weights` | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` |
| Bytes | 4,795,427,584 | 5,993,834,848 |
| SHA-256 | `6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be` | `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` |
| Hugging Face revision | `8b242b071c7ff77d34a57c42deb4450d36ce7c27` | `28a7093cc25bc151cc2b284c5570f12ce343fdcf` |
| Engine | `fermion-research` 0.3.37, Python 3.12 Windows wheel | PrismML llama.cpp fork, `prism-b12397-30256a2`, Windows CUDA 13.3 x64 build |
| Engine SHA-256 | `398db5f7271fece9c2192f3a404af1753aa74c41b4f6a3652a10d4efeaf353c3` | Main zip: `204a94955d4c2b00248f5dc404556a0c83b879184d7ec5238b9e30706cd24eb0`. Runtime zip: `1462a050eb4c684921ba51dcc4cc488a036674c3e73e9945ee705b854808d03e` |

`locks/models.toml` holds all of this, plus the PyTorch CUDA 12.8 build for Fermion (its documentation asks for that
on RTX 50 cards) and every Python package hash. The runner refuses to start if a hash differs. The versions are frozen
for v1 even if a vendor releases a newer one; a new version means a new, separate result.

PrismML's demo pins an older build (`b12368`). If `b12397` fails the trial for a technical reason, the lock may move to
`b12368` under the rules in section 9.

### Settings

| Setting | Both models | Why |
|---|---|---|
| Context requested | 32,768 tokens | This is the claim being tested. |
| Cache | 4-bit (`--kv compact`; `-ctk q4_0 -ctv q4_0`) | The vendor's 32K claim depends on it, and a like-for-like choice for Bonsai. |
| Requests at once | 1 (`--parallel 1`; `-np 1`) | One person at a PC. |
| Speculative decoding | Off (`--no-spec`; the non-MTP file) | Fewer variables, less memory. The table says speeds exclude it. |
| Reasoning effort | `medium` | Both vendors support this level by name. Bonsai's default is `xhigh`, which its card calls most accurate, so the README must say it was not used. |
| Placement | Whole model on the GPU (`-ngl 99`), automatic fitting off | Otherwise part of the model could move to the CPU and hide that it does not fit. |
| Thinking limit | 4,096 tokens | Fits the night, and matches Fermion's own default at `medium`. |
| Whole answer limit | 6,144 tokens | Leaves 2,048 for the visible answer. |
| Sampling | Vendor's recommendation: Neutrino-2 temperature 0.6 with the engine's default top-p; Bonsai temperature 1.0, top-p 0.95, top-k 20, min-p 0 | Tests each model as its maker says to use it. |
| Seed | `20261226 + question number`, sent with each request | Repeatable. |
| Prompt caching between questions | Off where the engine allows it | Keeps questions independent. |

The runner reads back the settings the engine reports (context size, cache mode) and saves them. If an engine gives
less than 32K, the table shows the real size.

Fixed seeds may still not give identical text on a GPU. The trial asks five questions twice and publishes how many
matched exactly.

## 6. Test set

Built once by a script from pinned dataset revisions, then committed as plain JSON Lines with a SHA-256. Nobody
downloads datasets at run time.

| Part | Questions | Source | Scoring |
|---|---:|---|---|
| Reasoning | 196 (14 from each of 14 subjects) | MMLU-Pro test (MIT), revision `b189ec765aa7ed75c8acfea42df31fdae71f97be` | Final letter matches |
| Tools, should call | 64 (32 `live_simple`, 32 `live_multiple`) | BFCL v3 (Apache-2.0), revision `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda` | Right function, and arguments match an accepted answer |
| Tools, should not call | 40 (`irrelevance`) | Same | No call made |
| **Main total** | **300** | | |
| Long context | 15 (5 each at about 8K, 16K and 26K tokens) | Generated by our script | Finds the planted fact |
| Trial | 20 | GSM8K test (MIT), revision `740312add88f781978c0658806c59bc2815b9866` | Final number matches |
| Trial extras | 6 | 5 unused BFCL questions and 1 generated 26K prompt | Checks the plumbing and peak memory, not scored |

- Selection uses seed `20261226`. Trial and long-context questions never count towards the 300.
- GSM8K is only a trial. Vendors claim about 96% there, so it cannot separate good models: 19 of 20 correct would
  mean anywhere from 76% to 99%.
- The longest prompt is 26K because the 6,144-token answer must also fit inside 32,768.
- No main question may exceed 8,000 tokens in either model's tokenizer, so all 300 still fit at a 16K context.
- The 300 main prompts are identical for both models. Each engine applies its model's own chat format.
- MMLU-Pro prompts list the options and ask for a last line of `Answer: X`. The scorer reads the last such line in the
  visible answer, never the hidden thinking. `Final Answer: X` and `Answer: X. text` also count. A missing or malformed line counts as not correct and is counted
  separately as "no usable answer".
- Tool names and types are converted to the OpenAI format the same way for both (dots become underscores, `dict`
  becomes `object`, `float` becomes `number`). Our tool score is a BFCL subset, **not an official BFCL score**, and
  the README says so.
- Long-context filler is original generated text. Lengths are measured with each model's own tokenizer, so both get
  the same number of tokens. The text therefore differs slightly, and each model has its own committed file.

## 7. What is measured

- **Accuracy:** reported separately for reasoning and tools, never as a single blended score. Every failure
  (limit reached, crash, no usable answer) stays in the total as not correct.
- **Error bars:** Wilson 95% intervals. As a guide, at a score near 80% they are about ±5.6 points for 196 questions
  and ±7.7 points for 104.
- **Comparing the two:** both answer the same questions, so we use an exact McNemar test on each part. Unless
  p < 0.05, the README says "no clear difference".
- **Unfinished answers:** the share that hit the token limit with no final answer.
- **Repetition:** one rule of ours, applied to the saved thinking and answer of both models: the same words at least 4
  times back to back, 24 words or more in total, in a block of 1 to 200 words that contains a letter. It misses loops
  in which a word or number changes each time. (Changed with the owner's approval on 2026-12-26: the first rule, 6 words
  4 times within 120 words, also flagged ordinary option-by-option reasoning.) It is tested against hand-made examples and frozen before the real run.
- **Bad tool calls:** counted by type: wrong function, wrong arguments, invalid JSON, call when none was needed, no
  call when one was needed.
- **Memory:** total GPU memory in use, read through NVIDIA's NVML library four times a second. We publish the idle
  level before the engine starts, the peak, and the difference. If a run was started more than once, the idle level
  is the one from the start that reached the peak. (See `docs/corrections.md`.)
- **Model parts in normal RAM:** an engine may itself keep part of a model off the card to fit. Fermion does this and
  says so when it starts. We save each engine's startup messages and show this in a note under the table. (Added on
  2026-12-26 after the first trial on the real card.)
- **Normal RAM used by the card:** Windows can silently move GPU data to system RAM, which hides an out-of-memory
  problem and slows everything down. The runner reads the Windows "GPU Process Memory, Shared Usage" counter for the
  engine, only while the model is answering. The counter can also include RAM the engine set aside on purpose, so the
  table does not call it a spill. (Changed with the owner's approval on 2026-12-26: on the real card Neutrino-2 used
  6 GB of it for about 20 seconds while loading, then a steady 1.4 GB.)
  If the counter is unavailable, the table says "not measured".
- **Speed:** generation speed and time to first token, measured by our client on five fixed prompts, three times each
  after a warm-up. The median and range are published. Tokens differ between models, so this is described as speed of
  the model and engine together.

**Known limit on repetition.** We read Fermion 0.3.37's Python code. It watches for repetition and ends the thinking
or the answer itself. It also fills in missing required tool arguments and stops repeated tool calls. So the figures
describe what a user sees from model and engine together, not the model alone. The README must say this next to the
numbers. The engine reports these actions in an extra field of its reply, which we save and count.
(Corrected on 2026-12-26: an earlier version said there was no clear marker.)

## 8. How it works

    run.ps1 (one command)
      -> set up and check hashes
      -> pick the next unfinished model
      -> start engine -> trial (go or no-go) -> speed -> 300 questions -> long context -> stop engine
      -> score -> table

| Part | Job |
|---|---|
| `engines` | Start, health-check and stop an engine. One small adapter each for Fermion, PrismML and the fake engine. |
| `client` | Sends one request to the local OpenAI-style API and records the streamed reply with timings. |
| `testset` | Loads the committed questions and checks their hash. |
| `monitor` | Samples GPU memory in the background. |
| `scoring` | Turns saved replies into right, wrong and failure types. Needs no GPU or engine. |
| `report` | Calculates error bars and writes the table. |
| `runner` | Runs the steps in order, saves progress and resumes. |

**The fake engine** is a small local web server with the same API. It plays scripted replies: correct, wrong,
limit reached, repeating, broken tool call, crash mid-answer and slow. It exercises the same client, scoring, resume
and report code as a real run. The GPU monitor is replaced by scripted readings.

### On the PC

Needs a current NVIDIA driver, [uv](https://docs.astral.sh/uv/) (which supplies Python 3.12) and about 25 GB free disk
space (estimate). The runner checks these first and says how to fix anything missing.

```powershell
.\run.ps1
```

That one command does the setup, the trial and the full run for **one model**, then builds the table. Run the same
command the next night for the other model. If a run was interrupted, the same command resumes it. Two optional
switches: `-Trial` stops after the trial, and `-Model neutrino-2` or `-Model bonsai-2.5` picks the model.

The trial is an automatic go or no-go check. It passes if the engine starts, all 26 replies arrive, thinking and tool
calls can be read, and memory is recorded. Its GSM8K score is shown but never decides whether to continue. If it
passes, the full run starts without asking.

- The trial prints a projected finish time from measured speed. The 7-hour figure is only an estimate: 2,000 tokens an
  answer at 23 tokens a second, a speed someone else reported for the older Bonsai 2 on an 8GB laptop. If every answer
  used all 6,144 tokens, a model would take about 22 hours at that speed.
  A long projection does not stop the run or change any setting; it simply continues on another night.
- Windows sleep is blocked while it runs. The README asks people to close other GPU programs, and the runner warns if
  more than 1 GB of GPU memory is already in use.

### When things go wrong

- **Connection lost or engine crash:** restart the engine and retry that question once. If it fails again, it is
  recorded as an engine failure and counted as not correct. All restarts are shown.
- **Fit check.** Each model gets one of three published outcomes at 32K:
  - *fits*: runs the 26K trial prompt with no more than 512 MiB in normal RAM (or "not
    measured"). A small amount is normal, and the raw peak is always published;
  - *runs, partly in normal RAM*: runs, but uses more than 512 MiB of normal RAM. It continues at 32K and the slowdown is part of the result;
  - *does not fit*: fails to start, or runs out of memory in the trial. The runner tries 16K once. The main questions
    then run at 16K, and the table says so. If 16K also fails, the row reads "does not run".
    If the engine starts but gives less than 32K, the test continues at the size it gives, as long as that is at least
    14,144 tokens (an 8,000-token question plus the answer), and the table shows that size.
- **Different context sizes:** the two models are still compared on the 300 main questions, because all of them fit at
  16K. Long-context prompts that do not fit count as not found.
- **Five questions in a row fail with engine errors:** stop and keep the data. The row reads "did not finish: N of
  300 answered", with no accuracy score. Running the command again starts one more attempt from that point; if it
  stops again, that is the published result.
- **PC restarts:** resume from the last saved answer. Resuming is refused if any setting, hash, driver or version
  changed.

### Saved results

    results/<date>-<model>-<short id>/
      manifest.json    hashes, versions, driver, Windows build, exact engine command, settings, test set hash
      answers.jsonl    each request, full reply, thinking, timings, stop reason
      memory.csv       memory samples
      summary.json     every number in the table, with its counts

Manifests leave out the user name, computer name and personal folder paths.

## 9. Rules that keep it honest

1. **Freeze first.** The test set, settings and scoring rules are committed and tagged `v1-freeze` before anything
   runs on the PC. The runner refuses a full run from any other code version, and results record the commit.
   Settings may change only if a trial fails for a technical reason and before any of that model's 300 questions has
   been asked. The change and its reason are committed and tagged `v1-freeze-2`, and both models must use the same tag.
2. A later scoring bug is fixed in the open: re-score both models from saved answers and say what changed.
3. Fake-engine results carry `"mock": true`. The report code refuses to put them in the public table, and a test
   proves it.
4. Until the PC run exists, the README says "No results yet".
5. A run that did not finish is shown as such, never as complete and never left out.
6. The run is published whichever model does better, including failures.

## 10. The results table

One row per model, generated from `summary.json`, never typed by hand.

| Model | Fits at 32K? | Reasoning (95% range) | Tools (95% range) | Unfinished | Repetition | Peak GPU memory | Normal RAM used by the card | Real context | Long-context finds | Tokens/s |
|---|---|---|---|---|---|---|---|---|---|---|
| Neutrino-2 | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| Bonsai 2.5 27B | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |

Below it: the limits of the test, the exact versions, and links to raw answers.

## 11. Tests (no GPU)

Run by GitHub Actions on Linux and Windows:
- scoring, including awkward answers and each kind of bad tool call;
- the repetition rule on looping text, normal text, code and maths;
- error bars and the McNemar test against known values;
- a full fake run, an interrupted and resumed run, a crash, and a refusal after a setting changes;
- hash mismatches stop the run, and fake results cannot reach the README;
- rebuilding the table from saved results gives exactly the same file.

What these cannot prove: that the real engines start on the owner's PC, that the memory counters work there, or how
long a run takes. Only the trial on the PC shows that.

## 12. Done means

1. All tests pass with the fake engine on Linux and Windows.
2. The freeze is tagged and the trial has been run on the owner's PC with both engines.
3. Each model has a published outcome with its raw answers: a full run, "did not finish" or "does not run". The README
   table is generated from them.

Item 1 can be finished in the cloud session. Items 2 and 3 need the PC.

## 13. Calls made in this document

Proposed by us and accepted with the design: the 196/104 split, the settings in section 5, the exact versions, no
speculative decoding, `medium` reasoning effort, the 16K fallback, the
repetition rule, uv, MIT for our code, and leaving Majorana-1 for later.

Left to the builder: file layout inside the package, libraries for HTTP and testing, long-context wording, log format
and console output.
