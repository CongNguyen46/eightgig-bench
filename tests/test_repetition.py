from pathlib import Path

import pytest

from eightgig_bench.repetition import has_repetition
from eightgig_bench.testset import load_part

SAMPLES = Path(__file__).parent / "samples"
SENTENCE = "I should check the build again now. "


def test_four_copies_count():
    assert has_repetition(SENTENCE * 4)


def test_three_copies_do_not():
    assert not has_repetition(SENTENCE * 3)


def test_copies_must_not_overlap():
    assert not has_repetition("a " * 20)  # only three separate copies of six words
    assert has_repetition("a " * 24)


def test_copies_spread_over_a_long_text_do_not_count():
    filler = " ".join(f"word{i}" for i in range(90))
    assert not has_repetition(" ".join(SENTENCE + filler + str(i) for i in range(4)))


def test_loop_in_the_middle_of_a_long_text_counts():
    prose = (SAMPLES / "prose.txt").read_text(encoding="utf-8")
    assert has_repetition(prose + SENTENCE * 4 + prose)


def test_case_and_punctuation_are_ignored():
    assert has_repetition("Fix the import, then run it! " + "fix THE import then run it... " * 3)


def test_vietnamese_loop_counts():
    assert has_repetition("Tôi cần kiểm tra lại bản dựng. " * 4)


@pytest.mark.parametrize("name", ["prose.txt", "code.txt", "maths.txt"])
def test_ordinary_text_is_not_flagged(name):
    assert not has_repetition((SAMPLES / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "text",
    [
        " ".join(f"Option {o}: This is not correct because the {k} is wrong." for o, k in zip("ABCDEF", "abcdef")),
        " ".join(f"Step {i}: multiply both sides of the equation by {i + 2}." for i in range(8)),
        " ".join(f"Year {i}: interest = 1000 x 0.05 = 50, total {1000 + 50 * i}." for i in range(1, 8)),
        "0 " * 24,
        "2 + " * 24,
    ],
)
def test_similar_steps_and_numbers_are_not_a_loop(text):
    assert not has_repetition(text)


def test_a_long_paragraph_in_a_loop_counts():
    paragraph = " ".join(f"word{i}" for i in range(80)) + " "
    assert has_repetition("Start. " + paragraph * 4)
    assert not has_repetition("Start. " + paragraph * 3)


def test_no_frozen_question_is_flagged_by_its_own_text():
    assert not [q.id for q in load_part("main") if has_repetition(q.messages[-1]["content"])]


def test_empty_text():
    assert not has_repetition("")
