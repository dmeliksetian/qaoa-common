"""
Exact QAOA simulation, reference-point optimization and parameter grids.

QAOASimulator evolves the statevector of build_qaoa_circuit's ansatz directly
(cost phases on the energy table, mixer rotations by index arithmetic), without
building circuits. It reproduces the circuit's state up to a global phase
(tested), and is fast enough for repeated optimization up to n ~ 20.

optimize_params finds a reference point theta0 = (gammas, betas) by multi-start
bounded Powell on the exact expected cost. It is deterministic for a given seed.
For the XY ring, each beta is kept at least beta_margin away from k*pi/2, where
the mixer is a fixed permutation of bitstrings (a SWAP network) and the circuit
stops being an optimization.

grid / grid_circuits build the (gamma, beta) landscape grid used by both
experiment repositories; circuits come back bound and MEASURED.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import product

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import minimize

from .circuit import MIXERS, Problem, bind_params, cost_matrix, ring_pairs


def energy_table(M: np.ndarray) -> np.ndarray:
    """x^T M x for every bitstring index (bit i of the index = qubit i = x_i)."""
    M = np.asarray(M, dtype=float)
    n = M.shape[0]
    X = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)
    return np.einsum("si,ij,sj->s", X, M, X)


class QAOASimulator:
    """Exact statevector of build_qaoa_circuit(problem, p, mixer, start).

    cost:  the matrix of the cost layer (cost_matrix(problem, mixer)).
    mixer: "x" or "xy_ring".
    start: XY ring only. None = W pairs on ring_pairs(n); a list of pairs = W pairs
           on those pairs; a 0/1 sequence of length n = that basis state; or a
           normalized statevector of length 2^n.
    """

    def __init__(self, cost: np.ndarray, mixer: str = "x", start=None):
        if mixer not in MIXERS:
            raise ValueError(f"mixer must be one of {MIXERS}, got {mixer!r}")
        self.mixer = mixer
        self.energies = energy_table(cost)
        self.n = n = np.asarray(cost).shape[0]
        idx = np.arange(2 ** n)
        self.hamming = np.zeros(idx.size, dtype=np.int8)
        for i in range(n):
            self.hamming += ((idx >> i) & 1).astype(np.int8)
        if mixer == "x":
            if start is not None:
                raise ValueError("the X mixer starts from |+>^n; `start` applies to mixer='xy_ring'")
            self.start = np.full(idx.size, 2 ** (-n / 2), dtype=complex)
            self._flips = [idx ^ (1 << i) for i in range(n)]
        else:
            self.start = self._xy_start(start)
            # Edge (i, i+1 mod n): exp(-i*beta*(XX+YY)/2) swaps |01> <-> |10> on (i, j)
            # with amplitude -i*sin(beta) and leaves |00>, |11> unchanged.
            self._edges = []
            for i in range(n):
                j = (i + 1) % n
                moves = ((idx >> i) & 1) != ((idx >> j) & 1)
                self._edges.append((moves, idx ^ ((1 << i) | (1 << j))))

    @classmethod
    def from_problem(cls, problem: Problem, mixer: str = "x", start=None) -> "QAOASimulator":
        return cls(cost_matrix(problem, mixer), mixer, start)

    def _xy_start(self, start) -> np.ndarray:
        n = self.n
        if start is None or (len(start) and np.ndim(start[0]) == 1):
            pairs = ring_pairs(n) if start is None else [tuple(p) for p in start]
            if sorted(q for pr in pairs for q in pr) != list(range(n)):
                raise ValueError("pairs must cover every qubit exactly once")
            v = np.zeros(2 ** n, dtype=complex)
            for choice in product((0, 1), repeat=len(pairs)):
                v[sum(1 << (a if c else b) for (a, b), c in zip(pairs, choice))] = 1.0
            return v / np.linalg.norm(v)
        start = np.asarray(start)
        if start.shape == (n,):
            v = np.zeros(2 ** n, dtype=complex)
            v[int(sum(int(b) << i for i, b in enumerate(start)))] = 1.0
            return v
        if start.shape == (2 ** n,):
            return start.astype(complex) / np.linalg.norm(start)
        raise ValueError("start must be pairs, n bits or a 2^n statevector")

    def state(self, gammas, betas) -> np.ndarray:
        gammas, betas = np.atleast_1d(gammas), np.atleast_1d(betas)
        if gammas.size != betas.size:
            raise ValueError("need as many gammas as betas")
        psi = self.start.copy()
        for g, b in zip(gammas, betas):
            psi = psi * np.exp(-1j * g * self.energies)
            c, s = np.cos(b), np.sin(b)
            if self.mixer == "x":                       # RX(2b) = cos b - i sin b X per qubit
                for flip in self._flips:
                    psi = c * psi - 1j * s * psi[flip]
            else:
                for moves, partner in self._edges:
                    new = psi.copy()
                    new[moves] = c * psi[moves] - 1j * s * psi[partner][moves]
                    psi = new
        return psi

    def probs(self, gammas, betas) -> np.ndarray:
        return np.abs(self.state(gammas, betas)) ** 2

    def expectation(self, gammas, betas) -> float:
        """Exact <x^T M x> of the cost matrix over all outcomes."""
        return float(self.probs(gammas, betas) @ self.energies)


@dataclass
class OptResult:
    gammas: list[float]
    betas: list[float]
    energy: float                  # exact expected cost <x^T M x>
    q: float | None = None         # report metric, if a Scorer was given
    feas_frac: float | None = None
    starts: int = 0
    seed: int = 0
    at_bound: list[str] = field(default_factory=list)   # e.g. ["γ[1] at 6.2832"]
    all_energies: list[float] = field(default_factory=list, repr=False)


def optimize_params(sim: QAOASimulator, p: int = 1, starts: int = 16, seed: int = 0,
                    beta_margin: float = 0.2, gamma_range=(0.0, 2 * np.pi),
                    objective: str = "energy", scorer=None, maxiter: int = 3000) -> OptResult:
    """Reference point theta0 by multi-start bounded Powell on the exact simulator.

    objective "energy" minimizes <x^T M x> (for the XY ring, where every shot is
    feasible, this is the same as maximizing q); "q" maximizes the report metric
    q of `scorer` (a qaoa_common.Scorer on the same qubits).
    Starts: gamma uniform in gamma_range; beta uniform in (0, pi) for the X mixer,
    and for the XY ring in one of the four intervals
    [k*pi/2 + beta_margin, (k+1)*pi/2 - beta_margin] of (0, 2*pi), chosen at random
    per layer and kept as bounds. gamma_range suits a cost normalized to max|M| = 1.

    If the best point lies on a bound, the result lists those parameters in
    `at_bound` and a warning is issued: on a gamma bound the optimum may lie
    outside gamma_range (widen it); on a beta-margin bound the optimizer is being
    pulled towards a SWAP-network point.
    """
    if objective not in ("energy", "q"):
        raise ValueError("objective must be 'energy' or 'q'")
    if objective == "q" and scorer is None:
        raise ValueError("objective 'q' needs a scorer")
    if sim.mixer == "xy_ring" and not 0 <= beta_margin < np.pi / 4:
        raise ValueError("beta_margin must be in [0, pi/4)")

    def score(v):
        P = sim.probs(v[:p], v[p:])
        if objective == "energy":
            return float(P @ sim.energies)
        return -scorer.stats(P).q

    rng = np.random.default_rng(seed)
    best, values = None, []
    for _ in range(starts):
        lo, hi = [gamma_range[0]] * p, [gamma_range[1]] * p
        for _layer in range(p):
            if sim.mixer == "x":
                lo.append(0.0); hi.append(np.pi)
            else:
                k = int(rng.integers(4))
                lo.append(k * np.pi / 2 + beta_margin); hi.append((k + 1) * np.pi / 2 - beta_margin)
        x0 = rng.uniform(lo, hi)
        r = minimize(score, x0, method="Powell", bounds=list(zip(lo, hi)),
                     options={"maxiter": maxiter, "xtol": 1e-6, "ftol": 1e-10})
        values.append(float(r.fun))
        if best is None or r.fun < best.fun:
            best, best_bounds = r, (lo, hi)
    g, b = [float(v) for v in best.x[:p]], [float(v) for v in best.x[p:]]
    names = [f"γ[{i}]" for i in range(p)] + [f"β[{i}]" for i in range(p)]
    at_bound = [f"{nm} at {v:.4f}" for nm, v, l, h in zip(names, best.x, *best_bounds)
                if min(abs(v - l), abs(v - h)) < 1e-5]
    if at_bound:
        warnings.warn(f"optimize_params: best point on a search bound ({', '.join(at_bound)}); "
                      "widen gamma_range, or the optimum is pulled towards a SWAP point",
                      RuntimeWarning, stacklevel=2)
    out = OptResult(g, b, sim.expectation(g, b), starts=starts, seed=seed,
                    at_bound=at_bound, all_energies=values)
    if scorer is not None:
        st = scorer.stats(sim.probs(g, b))
        out.q, out.feas_frac = st.q, st.feas_frac
    return out


def grid(gamma0: float, beta0: float, half_width=0.4, n_points: int = 7):
    """(gammas, betas, points) of an n_points x n_points (gamma, beta) grid centred
    on (gamma0, beta0). half_width is one value for both axes or a pair
    (gamma half-width, beta half-width). points is gamma-major: index =
    gi * n_points + bi, the order of the grids_*.npz files (param_index)."""
    hw_g, hw_b = (half_width, half_width) if np.ndim(half_width) == 0 else half_width
    if not (hw_g > 0 and hw_b > 0):
        raise ValueError("half-widths must be positive")
    gammas = np.linspace(gamma0 - hw_g, gamma0 + hw_g, n_points)
    betas = np.linspace(beta0 - hw_b, beta0 + hw_b, n_points)
    return gammas, betas, [(float(g), float(b)) for g in gammas for b in betas]


def grid_circuits(qc: QuantumCircuit, points) -> list[QuantumCircuit]:
    """Bound, MEASURED circuits, one per point. A point is (gamma, beta) for p = 1
    or (gammas, betas) lists for any p. One classical register, Qiskit bit order."""
    out = []
    for g, b in points:
        c = bind_params(qc, np.atleast_1d(g), np.atleast_1d(b))
        c.measure_all()
        out.append(c)
    return out
