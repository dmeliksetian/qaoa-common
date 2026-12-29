"""Shared fixtures for the qaoa_common test suite."""
import itertools

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")  # headless: no display needed


def all_bitstrings(n: int) -> np.ndarray:
    """All x in {0,1}^n, row k = little-endian bits of k (bit i = qubit i)."""
    return ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(int)


def random_symmetric(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    return (a + a.T) / 2


@pytest.fixture
def portfolio6():
    """A 6-asset, k=3 synthetic portfolio: (mu, sigma)."""
    from qaoa_common import synthetic_instance
    _, mu, sigma, _ = synthetic_instance(seed=1, n=6, k=3)
    return mu, sigma


@pytest.fixture
def bits():
    return all_bitstrings


@pytest.fixture
def rand_q():
    return random_symmetric


@pytest.fixture
def feasible(request):
    def _feasible(n, k):
        return [np.array(x) for x in itertools.product([0, 1], repeat=n) if sum(x) == k]
    return _feasible
