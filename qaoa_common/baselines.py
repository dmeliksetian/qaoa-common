"""
Classical baselines for the cardinality-constrained QUBO: simulated annealing over
swap moves, and random feasible sampling. Both stay inside the feasible set
(sum(x) == k), so the penalty term is constant and only the objective matters.

Temperatures are given in units of T_unit. With T_unit=None (default) the unit is
the standard deviation of the energy over random feasible portfolios, so the same
schedule behaves the same for normalized and unnormalized Q. T_unit=1.0 gives
absolute temperatures, as in the original run_sa_baseline.py.
"""
from __future__ import annotations

import numpy as np


def _rng(rng) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def random_feasible(n: int, k: int, rng) -> np.ndarray:
    """A uniformly random x in {0,1}^n with exactly k ones (float array)."""
    x = np.zeros(n)
    x[_rng(rng).choice(n, size=k, replace=False)] = 1.0
    return x


def feasible_energy_sd(Q: np.ndarray, k: int, samples: int = 2000, seed: int = 0) -> float:
    """Standard deviation of x^T Q x over random feasible x (fixed seed, own generator)."""
    rng = np.random.default_rng(seed)
    n = Q.shape[0]
    e = [x @ Q @ x for x in (random_feasible(n, k, rng) for _ in range(samples))]
    return float(np.std(e))


def simulated_annealing(Q, k: int, restarts: int = 1000, rng=None, steps: int = 500,
                        T_start: float = 2.0, T_end: float = 0.01,
                        T_unit: float | None = None) -> tuple[float, np.ndarray]:
    """Best (x^T Q x, x) over `restarts` SA runs from random feasible starts.

    Each step swaps one selected for one unselected asset and accepts by the Metropolis
    rule, with T falling geometrically from T_start to T_end (times T_unit)."""
    Q = np.asarray(Q, dtype=float)
    rng = _rng(rng)
    n = Q.shape[0]
    unit = feasible_energy_sd(Q, k) if T_unit is None else float(T_unit)
    best_e, best_x = np.inf, None
    for _ in range(restarts):
        x = random_feasible(n, k, rng)
        e = float(x @ Q @ x)
        for step in range(steps):
            T = unit * T_start * (T_end / T_start) ** (step / steps)
            i = rng.choice(np.flatnonzero(x == 1))
            j = rng.choice(np.flatnonzero(x == 0))
            x_new = x.copy()
            x_new[i], x_new[j] = 0.0, 1.0
            e_new = float(x_new @ Q @ x_new)
            delta = e_new - e
            if delta < 0 or rng.random() < np.exp(-delta / T):
                x, e = x_new, e_new
        if e < best_e:
            best_e, best_x = e, x.copy()
    return best_e, best_x


def random_search(Q, k: int, samples: int = 1000, rng=None) -> tuple[float, np.ndarray]:
    """Best (x^T Q x, x) over `samples` uniformly random feasible x: the floor any
    optimizer should beat."""
    Q = np.asarray(Q, dtype=float)
    rng = _rng(rng)
    n = Q.shape[0]
    best_e, best_x = np.inf, None
    for _ in range(samples):
        x = random_feasible(n, k, rng)
        e = float(x @ Q @ x)
        if e < best_e:
            best_e, best_x = e, x.copy()
    return best_e, best_x
