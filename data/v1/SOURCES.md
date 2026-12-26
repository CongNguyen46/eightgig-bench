# Where the v1 questions come from

Built by `tools/build_testset.py` with fixed seeds. The exact source files and their SHA-256 hashes are in that script.
`SHA256SUMS` covers the question files the benchmark reads.

| Questions | Source | Licence |
|---|---|---|
| Reasoning (196) | [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) test set, TIGER-Lab | MIT |
| Tools (104, plus 5 in the trial) | [BFCL v3](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard), Gorilla LLM, UC Berkeley | Apache-2.0 |
| Trial maths (20) | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) test set, OpenAI | MIT |
| Long context and speed | Written or generated for this repo | MIT |

## What we changed

- Added our own instructions around the reasoning and maths questions.
- Converted tool descriptions to the OpenAI format: `dict`, `float` and `tuple` became `object`, `number` and `array`,
  `any` was dropped, and dots in function names became underscores.
- Left out questions longer than 8,000 tokens for either model.
- Left out tool questions whose published answer does not list exactly the parameters in the tool's own description, or
  has no published answer. Scoring those would measure a data problem, not the model.
- Replaced BFCL question `live_multiple_303-131-2` with another one from the same file, drawn with a fixed seed. Its
  published answer is the value `false`, but its own tool description only allows the text `"False"`.

Prompt lengths for Bonsai 2.5 are counted with the tokenizer of Qwen3.8-27B, its stated base model.
