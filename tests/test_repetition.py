from pathlib import Path

import pytest

from eightgig_bench.repetition import has_repetition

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


def test_empty_text():
    assert not has_repetition("")
