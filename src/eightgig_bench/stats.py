"""Error bars and the paired test."""

from math import comb, sqrt

Z = 1.96


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% range for k successes out of n, as fractions."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denominator = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / denominator
    half = Z * sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denominator
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided p-value from the questions that exactly one model got right."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)
