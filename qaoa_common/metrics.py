"""
Solution-quality metrics from measured counts or exact probabilities, for any backend.

Bit order: a counts key is a Qiskit bitstring, rightmost character = qubit 0, so
int(key, 2) is the index whose bit i is x_i. Probability vectors use the same index.

Headline metric:
    q = (E_unif - E_feas) / (E_unif - E_opt)
E_feas is the mean energy of the feasible shots, E_unif the mean over all C(n,k)
feasible bitstrings, E_opt the feasible optimum. q = 0 means the feasible shots look
uniformly random, q = 1 means every feasible shot is the optimum. q depends only on
energy differences between feasible states, so it is the same for f(x) and for the
penalised x^T Q x (on feasible x they differ by a constant), and for any scale of Q.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np

from .qubo import PortfolioInstance


def _index(key) -> int:
    key = str(key)
    if " " in key:   # Qiskit separates classical registers with spaces
        raise ValueError(f"counts key {key!r} spans several classical registers; "
                         "measure into one register (measure_all) before scoring")
    return int(key, 16) if key.startswith("0x") else int(key, 2)


def distribution(data, n: int, shots: bool | None = None) -> tuple[np.ndarray, np.ndarray, bool]:
    """(indices, weights, is_shots) from a counts dict, a list of counts dicts (pooled),
    or a length-2^n probability vector.

    is_shots says whether the weights are shot counts (standard errors defined) or
    probabilities (exact, no shot noise). A probability vector is always exact. For
    dicts, pass shots=True/False when known; otherwise integer weights with a total
    above 1.5 are taken as shots (some simulators return probabilities)."""
    if isinstance(data, np.ndarray) and data.dtype != object:
        if data.shape != (2 ** n,):
            raise ValueError(f"probability vector must have length 2^{n}")
        if shots:
            raise ValueError("a probability vector has no shot noise; pass counts instead")
        idx = np.flatnonzero(data)
        return idx, data[idx].astype(float), False
    dicts = [data] if isinstance(data, dict) else list(data)
    acc: dict[int, float] = {}
    for d in dicts:
        for key, w in d.items():
            i = _index(key)
            acc[i] = acc.get(i, 0.0) + float(w)
    idx = np.fromiter(acc.keys(), dtype=np.int64, count=len(acc))
    w = np.fromiter(acc.values(), dtype=float, count=len(acc))
    if idx.size and idx.max() >= 2 ** n:
        raise ValueError(f"bitstring wider than {n} qubits")
    if shots is None:
        shots = bool(np.allclose(w, np.round(w)) and w.sum() > 1.5)
    return idx, w, bool(shots)


@dataclass(frozen=True)
class Stats:
    """Metrics of one distribution. *_se are standard errors from shot noise
    (nan for exact probabilities or when there are no feasible shots)."""
    total: float                 # shots (or 1.0 for probabilities)
    feasible: float              # feasible shots (or feasible probability mass)
    feas_frac: float             # fraction of shots that are feasible
    q: float                     # report metric, 0 = uniform feasible, 1 = optimum
    q_se: float
    e_feas: float                # mean energy of feasible shots
    e_all: float                 # mean energy of all shots (penalised energy table)
    best_feas: float             # lowest energy among feasible shots
    p_opt: float                 # fraction of all shots equal to x*
    p_opt_feas: float            # P(x* | feasible)
    p_opt_feas_se: float
    enrichment: float            # p_opt_feas * C(n,k); 1 = no preference for x*


class Scorer:
    """Energy table over all 2^n bitstrings plus the feasible-set constants q needs.

    Build it from a PortfolioInstance (energies = penalised QUBO objective, equal to
    f(x) on feasible x) or from a raw Q matrix (energies = x^T Q x, as the legacy
    files and scripts used). q, feasibility and p_opt agree between the two.

    The legacy ratios are plain quotients of Stats fields with a from_Q scorer:
    grid-average AR = e_all / e_opt, AR_bestfeas = best_feas / e_opt,
    E_feas_AR = e_feas / e_opt. They depend on the QUBO offset, so they are not
    comparable across penalties or instances; q is."""

    def __init__(self, energies: np.ndarray, k: int):
        self.energies = np.asarray(energies, dtype=float)
        self.n = int(np.log2(self.energies.size))
        if 2 ** self.n != self.energies.size:
            raise ValueError("energy table length must be a power of 2")
        self.k = int(k)
        idx = np.arange(2 ** self.n)
        weight = np.zeros(idx.size, dtype=np.int8)
        for i in range(self.n):                 # Hamming weight, low memory up to n ~ 24
            weight += (idx >> i) & 1
        self.feasible_mask = weight == self.k
        ef = self.energies[self.feasible_mask]
        self.n_feasible = comb(self.n, self.k)
        n_opt = int(np.isclose(ef, ef.min(), rtol=1e-12, atol=1e-12).sum())
        if n_opt > 1:   # P(x*) and enrichment assume a unique optimum
            raise ValueError(f"feasible optimum is {n_opt}-fold degenerate")
        self.e_opt = float(ef.min())
        self.e_worst = float(ef.max())
        self.e_unif = float(ef.mean())
        self.x_opt = int(np.flatnonzero(self.feasible_mask)[np.argmin(ef)])

    @classmethod
    def from_portfolio(cls, pf: PortfolioInstance) -> "Scorer":
        return cls(pf.qubo_energies(), pf.k)

    @classmethod
    def from_Q(cls, Q: np.ndarray, k: int) -> "Scorer":
        Q = np.asarray(Q, dtype=float)
        n = Q.shape[0]
        X = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)
        return cls(np.einsum("si,ij,sj->s", X, Q, X), k)

    def bits(self, index: int) -> np.ndarray:
        """x as a 0/1 array (x[i] = qubit i) for a bitstring index."""
        return (index >> np.arange(self.n)) & 1

    def q_of_mean(self, e_feas: float) -> float:
        return (self.e_unif - e_feas) / (self.e_unif - self.e_opt)

    def stats(self, data, shots: bool | None = None) -> Stats:
        """Metrics of counts or probabilities; `shots` as in distribution()."""
        idx, w, is_shots = distribution(data, self.n, shots)
        total = float(w.sum())
        e = self.energies[idx]
        ok = self.feasible_mask[idx]
        wf, ef = w[ok], e[ok]
        nf = float(wf.sum())
        nan = float("nan")
        e_all = float(w @ e / total) if total else nan
        p_opt = float(w[idx == self.x_opt].sum() / total) if total else nan
        if nf == 0:
            return Stats(total, 0.0, 0.0, nan, nan, nan, e_all, nan, p_opt, nan, nan, nan)
        m = float(wf @ ef / nf)
        var_shot = float(wf @ (ef - m) ** 2 / nf)          # per-shot variance, feasible shots
        span = self.e_unif - self.e_opt
        p_of = float(w[idx == self.x_opt].sum() / nf)
        q_se = np.sqrt(var_shot / nf) / span if is_shots else nan
        pof_se = np.sqrt(p_of * (1 - p_of) / nf) if is_shots else nan
        return Stats(total, nf, nf / total, self.q_of_mean(m), float(q_se), m, e_all,
                     float(ef.min()), p_opt, p_of, float(pof_se), p_of * self.n_feasible)

    def q_mde(self, probs: np.ndarray, shots: int, repeats: int = 1,
              alpha: float = 0.05, power: float = 0.8,
              feas_frac: float | None = None) -> dict:
        """Smallest q difference between two points, each measured with `repeats`
        circuits of `shots` shots, detectable by a two-sided z-test.

        The per-shot spread of energy among feasible states comes from the exact
        distribution `probs`. The number of feasible shots uses `feas_frac` when given
        (the feasibility expected on the device, from a noisy simulation or the repeat
        stage) and the ideal feasibility otherwise. On hardware the feasible fraction
        is lower than ideal, so leaving it out understates the MDE by sqrt(F_ideal/F)."""
        from scipy.stats import norm
        f_ideal = min(float(probs[self.feasible_mask].sum()), 1.0)   # rounding can give 1 + 1e-16
        f = f_ideal if feas_frac is None else float(feas_frac)
        if not 0 < f <= 1:
            raise ValueError(f"feas_frac must be in (0, 1], got {f}")
        pf = probs[self.feasible_mask] / f_ideal
        ef = self.energies[self.feasible_mask]
        sd = float(np.sqrt(pf @ (ef - pf @ ef) ** 2)) / (self.e_unif - self.e_opt)
        se_point = sd / np.sqrt(f * shots * repeats)
        mde = (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * np.sqrt(2) * se_point
        return dict(q=self.q_of_mean(float(pf @ ef)), ideal_feas_frac=f_ideal, feas_frac_used=f,
                    per_shot_sd=sd, se_point=float(se_point), mde=float(mde))
