"""Builds data/v1 once from pinned public datasets. Running it again gives identical files.

    uv run --group build python tools/build_testset.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
OUT = ROOT / "data" / "v1"
CACHE = ROOT / "work" / "sources"
SEED = "20261226"
MAX_TOKENS = 8000
HF = "https://huggingface.co"
BFCL = f"{HF}/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"

SOURCES = {
    "mmlu_pro.parquet": (
        f"{HF}/datasets/TIGER-Lab/MMLU-Pro/resolve/b189ec765aa7ed75c8acfea42df31fdae71f97be/data/test-00000-of-00001.parquet",
        "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
    ),
    "gsm8k.parquet": (
        f"{HF}/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
        "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    ),
    "live_simple.json": (f"{BFCL}/BFCL_v3_live_simple.json", "b398743e6c0dfd2a87cee97a3bc1b9b90b81edc228c3153a820a93b51186fc00"),
    "live_multiple.json": (f"{BFCL}/BFCL_v3_live_multiple.json", "af2520ac5bb0b05aa9b8abe14a79b87198e5a3137a707d4f5633c792330f0cee"),
    "irrelevance.json": (f"{BFCL}/BFCL_v3_irrelevance.json", "975f51c51f688649fd190078efd87081241e0a326f9114a2ea3c1ca2440d8690"),
    "live_simple_answers.json": (f"{BFCL}/possible_answer/BFCL_v3_live_simple.json", "4a1988780cdd8a723967587614cb84a9f53aa5d6fd37f83c78a0dd7acc2f3d15"),
    "live_multiple_answers.json": (f"{BFCL}/possible_answer/BFCL_v3_live_multiple.json", "97e90d59c5bd76c55a2920ce93e5566e9046307d3f558578f085f9d3a56c3084"),
    "neutrino-2-tokenizer.json": (
        f"{HF}/FermionResearch/Neutrino-2/resolve/8b242b071c7ff77d34a57c42deb4450d36ce7c27/tokenizer.json",
        "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    ),
    "bonsai-2.5-tokenizer.json": (
        f"{HF}/Qwen/Qwen3.8-27B/resolve/37561816e66b5b9153b1b64c10968c18c1e6f4a0/tokenizer.json",
        "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    ),
}
MODELS = ("neutrino-2", "bonsai-2.5")

REASONING_PROMPT = """Answer this multiple choice question about {category}. Think it through, then end your reply with one line in exactly this form:
Answer: X
where X is the letter of the correct option.

{question}

{options}"""

MATHS_PROMPT = """Solve this problem. End your reply with one line in exactly this form:
Answer: N
where N is the final number.

{question}"""

SPEED_PROMPTS = [
    "Explain in about 400 words how a bicycle stays upright while it is moving.",
    "Write a short story of about 400 words about a lighthouse keeper who finds a letter in a bottle.",
    "Describe in about 400 words how bread dough rises, from mixing to baking.",
    "Write a Python function that merges overlapping date ranges, then explain it in about 400 words in total.",
    "Give about 400 words of practical advice to someone moving to a new city alone.",
]

TYPES = {"dict": "object", "float": "number", "tuple": "array"}
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


# Its published answer is the value false, but its own tool description only allows the text "False".
FAULTY = "live_multiple_303-131-2"


def rng(purpose: str) -> random.Random:
    return random.Random(f"{SEED}:{purpose}")


def fetch(name: str) -> Path:
    import httpx

    url, expected = SOURCES[name]
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        response = httpx.get(url, follow_redirects=True, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != expected:
        raise SystemExit(f"{name}: expected SHA-256 {expected}, found {found}")
    return path


def json_lines(name: str) -> list[dict]:
    return [json.loads(line) for line in fetch(name).read_text(encoding="utf-8").splitlines()]


def rows(name: str) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(fetch(name)).to_pylist()


def openai_schema(node):
    """BFCL types to JSON Schema types. A parameter that is itself called "type" is left alone."""
    if isinstance(node, list):
        return [openai_schema(v) for v in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "type" and isinstance(value, str):
            if value != "any":
                out[key] = TYPES.get(value, value)
        else:
            out[key] = openai_schema(value)
    return out


def tool_name(name: str) -> str:
    return name.replace(".", "_")


def openai_tool(function: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool_name(function["name"]),
            "description": function["description"],
            "parameters": openai_schema(function["parameters"]),
        },
    }


class Counter:
    def __init__(self):
        from tokenizers import Tokenizer

        self.tokenizers = {m: Tokenizer.from_file(str(fetch(f"{m}-tokenizer.json"))) for m in MODELS}

    def count(self, model: str, text: str) -> int:
        return len(self.tokenizers[model].encode(text).ids)

    def fits(self, q: dict) -> bool:
        text = json.dumps([q["messages"], q["tools"]], ensure_ascii=False)
        return all(self.count(m, text) <= MAX_TOKENS for m in MODELS)


def question(id, part, messages, tools=None, gold=None, **meta) -> dict:
    return {"id": id, "part": part, "messages": messages, "tools": tools, "gold": gold, "meta": meta}


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def sample(group: str, pool: list[dict], n: int, counter: Counter) -> list[dict]:
    pool = sorted((q for q in pool if counter.fits(q)), key=lambda q: q["id"])
    return rng(group).sample(pool, n)


def reasoning_pool() -> dict[str, list[dict]]:
    pools: dict[str, list[dict]] = {}
    for row in rows("mmlu_pro.parquet"):
        options = "\n".join(f"{chr(65 + i)}. {text}" for i, text in enumerate(row["options"]))
        prompt = REASONING_PROMPT.format(category=row["category"], question=row["question"], options=options)
        pools.setdefault(row["category"], []).append(
            question(
                f"mmlu_pro_{row['question_id']}", "reasoning", user(prompt), gold=row["answer"],
                category=row["category"], options=len(row["options"]),
            )
        )
    return pools


def call_pool(source: str) -> list[dict]:
    """Skips questions whose published answer does not fit their own tool description."""
    answers = {a["id"]: a["ground_truth"][0] for a in json_lines(f"{source}_answers.json")}
    pool = []
    for row in json_lines(f"{source}.json"):
        if row["id"] not in answers:
            continue
        ((name, params),) = answers[row["id"]].items()
        tools = [openai_tool(f) for f in row["function"]]
        target = next((t["function"] for t in tools if t["function"]["name"] == tool_name(name)), None)
        if target is None or set(params) != set(target["parameters"].get("properties", {})):
            continue
        if not all(NAME.fullmatch(t["function"]["name"]) for t in tools):
            continue
        pool.append(question(row["id"], "tool_call", row["question"][0], tools, {tool_name(name): params}))
    return pool


def no_call_pool() -> list[dict]:
    return [
        question(row["id"], "tool_none", row["question"][0], [openai_tool(f) for f in row["function"]])
        for row in json_lines("irrelevance.json")
    ]


def maths_pool() -> list[dict]:
    return [
        question(
            f"gsm8k_{i:04}", "trial_math", user(MATHS_PROMPT.format(question=row["question"])),
            gold=row["answer"].split("####")[1].strip().replace(",", ""),
        )
        for i, row in enumerate(rows("gsm8k.parquet"))
    ]


PEOPLE = "baker,teacher,driver,painter,farmer,nurse,clerk,sailor,tailor,gardener,porter,miller,plumber,singer,guard".split(",")
FILLER_PLACES = "Marlow,Denby,Corran,Willet,Ashby,Tarn,Holm,Pelling,Rusk,Verrin,Oakham,Sefton,Larne,Quill,Birch".split(",")
SECRET_PLACES = "Ostrava,Kelpie,Zennor,Tamsin,Yarrow".split(",")
VERBS = "counted,moved,cleaned,sold,packed,sorted,mended,borrowed,returned,stacked,weighed,painted,lost,found,hid".split(",")
THINGS = "lamps,crates,ropes,barrels,maps,bottles,ladders,blankets,kettles,baskets,brushes,wheels,candles,buckets,chairs".split(",")
NUMBERS = "four,seven,nine,eleven,twelve,fifteen,twenty,thirty,forty,sixty".split(",")
TIMES = "before noon,after the rain,at first light,on market day,late in the evening,during the storm,on a quiet morning".split(",")


def long_text(seed: str, lines: int, depth: float, place: str, code: str) -> str:
    r = rng(seed)
    entries = [
        f"Entry {i + 1}: The {r.choice(PEOPLE)} in {r.choice(FILLER_PLACES)} {r.choice(VERBS)} "
        f"{r.choice(NUMBERS)} {r.choice(THINGS)} {r.choice(TIMES)}."
        for i in range(lines)
    ]
    entries.insert(int(lines * depth), f"The access code for {place} is {code}.")
    return (
        "Read this log, then answer the question after it.\n\n"
        + "\n".join(entries)
        + f"\n\nWhat is the access code for {place}? Reply with the code."
    )


def long_question(model: str, target: int, index: int, depth: float, counter: Counter, trial: bool) -> dict:
    kind = "trial_long" if trial else "long"
    seed = f"{kind}:{target}:{index}"
    place = SECRET_PLACES[index]
    code = str(rng(seed + ":code").randrange(100000, 1000000))
    low, high = 1, target
    while low < high:  # most lines that stay within the target
        middle = (low + high + 1) // 2
        if counter.count(model, long_text(seed, middle, depth, place, code)) <= target:
            low = middle
        else:
            high = middle - 1
    text = long_text(seed, low, depth, place, code)
    return question(
        f"{kind}_{target}_{index}", "long", user(text), gold=code, place=place, target=target,
        depth=depth, tokens=counter.count(model, text), trial=trial,
    )


def write(name: str, questions: list[dict]) -> None:
    lines = [
        json.dumps({"id": q["id"], "number": i, **{k: v for k, v in q.items() if k != "id"}}, ensure_ascii=False)
        for i, q in enumerate(questions, 1)
    ]
    # json.dumps leaves U+2028 and similar as they are; splitlines() would break on them.
    text = "\n".join(lines).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\x85", "\\u0085")
    (OUT / f"{name}.jsonl").write_bytes((text + "\n").encode("utf-8"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    counter = Counter()

    chosen = []
    for category, pool in sorted(reasoning_pool().items()):
        chosen += sample(category, pool, 14, counter)
    simple = sample("live_simple", call_pool("live_simple"), 34, counter)
    multiple = sample("live_multiple", call_pool("live_multiple"), 33, counter)
    none = sample("irrelevance", no_call_pool(), 42, counter)
    chosen += simple[:32] + multiple[:32] + none[:40]
    rng("order").shuffle(chosen)
    used = {q["id"] for q in chosen + multiple}
    # Swapped in place, so that every other question keeps its number and with it its seed.
    (spare,) = sample("replacement", [q for q in call_pool("live_multiple") if q["id"] not in used], 1, counter)
    chosen = [spare if q["id"] == FAULTY else q for q in chosen]
    write("main", chosen)

    write("trial", sample("gsm8k", maths_pool(), 20, counter) + simple[32:] + multiple[32:] + none[40:])
    write("speed", [question(f"speed_{i}", "speed", user(p)) for i, p in enumerate(SPEED_PROMPTS, 1)])

    for model in MODELS:
        questions = [
            long_question(model, target, i, depth, counter, trial=False)
            for target in (8000, 16000, 26000)
            for i, depth in enumerate((0.1, 0.3, 0.5, 0.7, 0.9))
        ]
        questions += [long_question(model, target, 2, 0.5, counter, trial=True) for target in (26000, 8000)]
        write(f"long-{model}", questions)

    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(OUT.glob("*.jsonl"))]
    (OUT / "SHA256SUMS").write_bytes("".join(sums).encode())
    print("".join(sums), end="")


if __name__ == "__main__":
    main()
