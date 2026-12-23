"""Unit tests for Wilson CI and exact McNemar statistical helpers."""

from __future__ import annotations

import math

from src.eval.stats_report import mcnemar_exact, wilson_ci


def test_wilson_ci_bounds_and_symmetry() -> None:
    lo0, hi0 = wilson_ci(0, 100)
    assert lo0 == 0.0
    assert 0.0 < hi0 < 0.05

    lo1, hi1 = wilson_ci(100, 100)
    assert hi1 == 1.0
    assert 0.95 < lo1 < 1.0

    lo, hi = wilson_ci(50, 100)
    assert math.isclose(lo, 1.0 - hi, rel_tol=1e-6)
    assert 0.39 < lo < 0.41
    assert 0.59 < hi < 0.61

    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_mcnemar_exact_values_and_symmetry() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 10) == 1.0
    assert math.isclose(mcnemar_exact(10, 0), 2.0 * (0.5**10), rel_tol=1e-9)
    assert math.isclose(mcnemar_exact(0, 10), mcnemar_exact(10, 0), rel_tol=1e-12)
    assert mcnemar_exact(1, 0) == 1.0
    assert mcnemar_exact(25, 3) < 0.001
    # Ensure no overflow for large discordant pair counts
    p_large = mcnemar_exact(600, 500)
    assert 0.0 < p_large < 0.01
