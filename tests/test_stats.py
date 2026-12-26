import pytest

from eightgig_bench.stats import mcnemar_exact, wilson


def test_wilson_known_values():
    assert wilson(19, 20) == pytest.approx((0.764, 0.991), abs=0.001)
    low, high = wilson(0, 300)
    assert low == 0
    assert high == pytest.approx(0.013, abs=0.001)


def test_wilson_all_correct_stays_within_one():
    assert wilson(20, 20)[1] == 1


def test_mcnemar_known_values():
    assert mcnemar_exact(1, 9) == pytest.approx(0.021484, abs=1e-6)
    assert mcnemar_exact(9, 1) == mcnemar_exact(1, 9)
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 0) == 1.0
