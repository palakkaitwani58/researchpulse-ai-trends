"""§9.2 exact random-ranking null: hand-computed and independently verified."""
from fractions import Fraction as F
from math import comb

import numpy as np
import pytest
from scipy.stats import hypergeom

from .. import evaluate as E


def test_hand_computed_two_year_toy():
    per_year = E.hypergeom_pmf_exact(4, 2, 2)
    assert per_year == [F(1, 6), F(4, 6), F(1, 6)]
    total = E.convolve_exact([per_year, per_year])
    assert total == [F(1, 36), F(8, 36), F(18, 36), F(8, 36), F(1, 36)]
    assert E.upper_tail(total, 3) == pytest.approx(0.25)


@pytest.fixture(scope="module")
def full():
    return E.null_distribution([(60, 15, 15)] * 4)


def test_full_size_moments_and_extremes(full):
    assert sum(full) == 1
    mean = sum(k * p for k, p in enumerate(full))
    var = sum(k * k * p for k, p in enumerate(full)) - mean ** 2
    assert mean == 15
    assert float(var) == pytest.approx(8.580508474576272, rel=1e-12)
    assert full[60] == F(1, comb(60, 15) ** 4)


def test_per_year_matches_scipy():
    pmf = E.hypergeom_pmf_exact(60, 15, 15)
    for k, p in enumerate(pmf):
        assert float(p) == pytest.approx(hypergeom.pmf(k, 60, 15, 15), abs=1e-12)


def test_tails_match_independent_simulation(full):
    sims = E.monte_carlo_null([(60, 15, 15)] * 4, draws=1_000_000, seed=42)
    check = E.verify_null(full, sims, [20, 22, 25])
    assert all(c["ok"] for c in check)
    assert E.upper_tail(full, 22) == pytest.approx(0.014647, abs=5e-7)


def test_verification_detects_a_wrong_distribution(full):
    wrong = E.null_distribution([(60, 15, 16)] * 4)        # deliberately wrong draw size
    sims = E.monte_carlo_null([(60, 15, 15)] * 4, draws=200_000, seed=1)
    with pytest.raises(AssertionError):
        E.verify_null(wrong, sims, [20])


def test_variable_positives_for_share20():
    pmf = E.null_distribution([(60, 10, 15), (60, 8, 15)])
    mean = sum(k * p for k, p in enumerate(pmf))
    assert mean == F(10 * 15, 60) + F(8 * 15, 60)
