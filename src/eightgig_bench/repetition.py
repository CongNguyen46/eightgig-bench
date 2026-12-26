"""One repetition rule for every model.

A text repeats when the same six words in a row appear at least four times,
without overlapping, inside any 120 words. Case and punctuation are ignored.
"""

import re

RUN = 6
COPIES = 4
WINDOW = 120
_WORD = re.compile(r"\w+")


def has_repetition(text: str) -> bool:
    words = _WORD.findall(text.lower())
    starts: dict[tuple[str, ...], list[int]] = {}
    for i in range(len(words) - RUN + 1):
        seen = starts.setdefault(tuple(words[i : i + RUN]), [])
        if seen and i < seen[-1] + RUN:
            continue
        seen.append(i)
        if len(seen) >= COPIES and i + RUN - seen[-COPIES] <= WINDOW:
            return True
    return False
