# eightgig-bench

**Does a tiny-quant language model hold up on an 8GB graphics card?**

Companies that shrink large models below 2 bits per weight mostly grade their own work. This repo asks two of those
models the same fixed questions on one real 8GB Windows PC and publishes what happened, including crashes, answers that
never finish and broken tool calls.

## Results

<!-- results:start -->
No results yet
<!-- results:end -->

## Models

| Model | File | Engine |
|---|---|---|
| [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) | 4.8 GB | Fermion's own, `fermion-research` 0.3.37 |
| [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | 6.0 GB | PrismML's llama.cpp build, `prism-b12397-30256a2` |

Each model runs on its vendor's own engine, because neither engine can run both compact files. Exact files and hashes are in
[`locks/models.toml`](locks/models.toml) and [`engines/fermion/uv.lock`](engines/fermion/uv.lock).

## Run it

You need Windows, an NVIDIA card with 8GB and a current driver, about 25 GB of free disk space, git and
[uv](https://docs.astral.sh/uv/). Close other programs that use the graphics card, then run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

This downloads and checks the files, runs a short trial, then tests **one model**. We expect it to take about a night. Run
the same command again for the other model. If anything interrupts it, the same command continues where it stopped.

| Add | To |
|---|---|
| `-Trial` | stop after the short trial |
| `-Model neutrino-2` or `-Model bonsai-2.5` | choose the model |
| `-Fake` | try the whole thing with a scripted stand-in, without a graphics card or downloads |

## What is measured

- **Reasoning:** 196 multiple choice questions, 14 from each of 14 subjects of MMLU-Pro.
- **Tools:** 104 questions from BFCL. In 64 the model should call the right function with the right arguments. In 40 it
  should not call anything.
- **Unfinished answers and repetition**, over the same 300 questions. An answer repeats when the same words
  come at least four times back to back, for 24 words or more. Loops that change a word or number each time are missed.
- **Long context:** finding one planted fact in 15 texts of about 8,000, 16,000 and 26,000 tokens.
- **Memory:** the highest total GPU memory in use, and the most normal RAM the card used while the model was
  answering. That can be RAM the engine set aside on purpose or memory Windows moved off a full card. Above 512 MiB the
  table says "partly in normal RAM". If an engine says it keeps part of a model there, a note under the table says so.
- **Speed:** five fixed prompts, three times each. The table shows the median and the range.

Every percentage comes with its count and a 95% Wilson range. The two models are compared with an exact McNemar test, and
the table only names a leader when p is below 0.05.

Both models get the same limits: 32,768 tokens of context, a 4-bit cache, up to 4,096 tokens of thinking and 6,144 tokens
for the whole answer. Sampling follows each vendor's recommendation. If a model does not fit at 32K, it is tested at 16K, or
at the smaller size its engine gives, and the table says so.

## Limits

- This is one PC and one night per model. Small differences will not show up.
- The scores describe a model together with its engine. Fermion's engine stops repetition by itself and fills in missing
  required tool arguments.
- Both models use medium reasoning effort. Bonsai's own default is higher, so it may do better with more time.
- The tool questions are a subset, so the score is not an official BFCL score.
- The questions are public, so a model may have seen them in training.
- Fixed seeds do not guarantee identical text on a graphics card. Five questions are asked twice to show how often it matches.

## Check a number

Each run is a folder in `results/`:

| File | Holds |
|---|---|
| `manifest.json` | hashes, versions, driver, settings and the exact engine command |
| `answers.jsonl` | every request and full reply |
| `memory.csv` | memory readings |
| `summary.json` | every number in the table |

To score all saved answers again and rebuild the table, on any system:

```bash
uv run eightgig-bench report
```

The questions, settings and scoring rules are frozen with a git tag before the first real run, and the runner refuses to
start from any other code. The full rules are in the
[design](docs/superpowers/specs/2026-12-26-eightgig-bench-design.md).

## Work on the code

```bash
uv run pytest -n 4
```

The tests need no graphics card and no network.

## Licences

The code is [MIT](LICENSE). Question sources and their licences are in [`data/v1/SOURCES.md`](data/v1/SOURCES.md). The models
and engines keep their own licences and are downloaded from their makers, not from here.
