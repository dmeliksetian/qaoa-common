"""Tests for qaoa_common.baselines."""
import numpy as np
import pytest

from qaoa_common import brute_force_optimal, build_portfolio
from qaoa_common.baselines import random_feasible, random_search, simulated_annealing


@pytest.fixture
def Q6(portfolio6):
    mu, sigma = portfolio6
    return build_portfolio(mu, sigma, k=3).Q


def test_random_feasible_has_k_ones():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = random_feasible(8, 4, rng)
        assert x.sum() == 4 and set(np.unique(x)) <= {0.0, 1.0}


@pytest.mark.parametrize("T_unit", [None, 1.0])
def test_sa_finds_optimum_and_stays_feasible(Q6, T_unit):
    e_bf, x_bf = brute_force_optimal(Q6, 3)
    e, x = simulated_annealing(Q6, 3, restarts=20, rng=1, steps=200, T_unit=T_unit)
    assert x.sum() == 3
    assert e == pytest.approx(e_bf) and np.array_equal(x, x_bf)


def test_sa_is_seed_reproducible(Q6):
    a = simulated_annealing(Q6, 3, restarts=5, rng=7, steps=50)
    b = simulated_annealing(Q6, 3, restarts=5, rng=7, steps=50)
    assert a[0] == b[0] and np.array_equal(a[1], b[1])


def test_relative_temperature_is_scale_free(Q6):
    """With T_unit=None, scaling Q by c gives the same trajectory and c times the energy."""
    a = simulated_annealing(Q6, 3, restarts=3, rng=2, steps=100)
    b = simulated_annealing(10.0 * Q6, 3, restarts=3, rng=2, steps=100)
    assert np.array_equal(a[1], b[1]) and b[0] == pytest.approx(10.0 * a[0])


def test_random_search_is_feasible_and_bounded(Q6):
    e_bf, _ = brute_force_optimal(Q6, 3)
    e, x = random_search(Q6, 3, samples=200, rng=3)
    assert x.sum() == 3 and e >= e_bf - 1e-12
    assert e == pytest.approx(float(x @ Q6 @ x))
