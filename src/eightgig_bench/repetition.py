"""One repetition rule for every model.

A text repeats when the same words come at least four times back to back, for at
least 24 words in total. The repeated block may be 1 to 200 words long and must
contain a letter. Case and punctuation are ignored.
"""

import re

COPIES = 4
SHORTEST_LOOP = 24
LONGEST_BLOCK = 200
_WORD = re.compile(r"\w+")


def has_repetition(text: str) -> bool:
    words = _WORD.findall(text.lower())
    return any(_loops(words, size) for size in range(1, min(LONGEST_BLOCK, len(words) // COPIES) + 1))


def _loops(words: list[str], size: int) -> bool:
    """In a loop, every word equals the one `size` words before it."""
    needed = max(COPIES * size, SHORTEST_LOOP) - size
    end = size + needed - 1
    while end < len(words):
        i = end
        while i > end - needed and words[i] == words[i - size]:
            i -= 1
        if i > end - needed:
            end = i + needed  # no loop can include word i, so continue after it
        elif any(c.isalpha() for word in words[end - size + 1 : end + 1] for c in word):
            return True
        else:
            end += 1
    return False
