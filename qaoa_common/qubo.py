"""
Portfolio problem, QUBO conversion, exact solution and per-portfolio score.

The constrained problem is a qiskit-opt-mapper OptimizationProblem:
    minimise  f(x) = -mu^T x + lam * x^T Sigma x   subject to  sum(x) = k,  x in {0,1}^n
It is turned into a QUBO with EqualityToPenalty (penalty weight P), so
    x^T Q x + offset = f(x) + P*(sum(x) - k)^2,   offset = P*k^2.
Always score solutions with f(x) (PortfolioInstance.objective), not x^T Q x:
on feasible x, x^T Q x = f(x) - P*k^2, and the large constant hides the real
spread between portfolios (approximation ratios near 1 for any feasible x).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from qiskit_opt_mapper import OptimizationProblem
from qiskit_opt_mapper.converters import EqualityToPenalty


def penalty_weight(mu, sigma, lam: float = 0.5, penalty_scale: float = 1.0) -> float:
    """P = penalty_scale * (sum|mu| + lam*sum|Sigma|). Scale 1.0 is the historical default."""
    return float(penalty_scale * (np.abs(mu).sum() + lam * np.abs(sigma).sum()))


def portfolio_program(mu, sigma, lam: float = 0.5, k: int = 3) -> OptimizationProblem:
    """Constrained portfolio problem: min -mu^T x + lam x^T Sigma x, sum(x) = k."""
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    n = len(mu)
    if sigma.shape != (n, n):
        raise ValueError(f"sigma must be {n}x{n}, got {sigma.shape}")
    if not np.allclose(sigma, sigma.T):
        raise ValueError("sigma must be symmetric")
    if not 0 < k < n:
        raise ValueError(f"need 0 < k < n, got k={k}, n={n}")
    qp = OptimizationProblem("portfolio")
    for i in range(n):
        qp.binary_var(f"x{i}")
    qp.minimize(linear=-mu, quadratic=lam * sigma)
    qp.linear_constraint(linear=np.ones(n), sense="==", rhs=k, name="budget")
    return qp


def check_qubo(problem: OptimizationProblem) -> None:
    """Raise ValueError unless problem is a QUBO: binary variables, no constraints, degree <= 2.

    OptimizationProblem also allows spin variables and higher-order terms. A Q matrix can't
    hold them, and to_ising ignores higher-order constraints, so they are rejected here."""
    if (problem.linear_constraints or problem.quadratic_constraints
            or problem.higher_order_constraints):
        raise ValueError("OptimizationProblem has constraints; convert it to a QUBO first")
    if problem.get_num_binary_vars() != problem.get_num_vars():
        raise ValueError("OptimizationProblem has non-binary variables; convert it to a QUBO first")
    if any(expr.to_dict() for expr in problem.objective.higher_order.values()):
        raise ValueError("OptimizationProblem has terms above degree 2; it is not a QUBO")


def qubo_matrix(qubo: OptimizationProblem) -> tuple[np.ndarray, float]:
    """Symmetric Q and constant with x^T Q x + constant == qubo objective, for binary x."""
    check_qubo(qubo)
    lin = qubo.objective.linear.to_array()
    quad = qubo.objective.quadratic.to_array(symmetric=True)
    Q = quad + np.diag(lin)  # x_i^2 = x_i for binary x
    return Q, float(qubo.objective.constant)


@dataclass(frozen=True)
class PortfolioInstance:
    qp: OptimizationProblem      # constrained problem; qp.objective is f(x)
    qubo: OptimizationProblem    # penalised, unconstrained
    Q: np.ndarray             # symmetric matrix of qubo (scaled if normalized)
    offset: float             # (x^T Q x) / scale + offset == qubo objective
    scale: float              # 1.0, or 1/max|Q| if normalized
    penalty: float
    k: int

    def objective(self, x) -> float:
        """True portfolio objective f(x), the quantity to report."""
        return float(self.qp.objective.evaluate(np.asarray(x)))

    def is_feasible(self, x) -> bool:
        return bool(int(np.asarray(x).sum()) == self.k)

    def feasible_set(self):
        """All C(n,k) feasible x with f(x), sorted best first."""
        n = self.Q.shape[0]
        out = []
        for idx in combinations(range(n), self.k):
            x = np.zeros(n, dtype=int)
            x[list(idx)] = 1
            out.append((self.objective(x), x))
        out.sort(key=lambda t: t[0])
        return out

    def optimum(self):
        """(f_opt, x_opt) over the feasible set (brute force)."""
        return self.feasible_set()[0]

    def qubo_energies(self, chunk: int = 1 << 16) -> np.ndarray:
        """Penalised QUBO objective for all 2^n bitstrings (index k = little-endian bits,
        bit i = qubit i): (x^T Q x)/scale + offset. Practical up to n of about 20."""
        n = self.Q.shape[0]
        Q_raw = self.Q / self.scale
        out = np.empty(2 ** n)
        for start in range(0, 2 ** n, chunk):
            k = np.arange(start, min(start + chunk, 2 ** n))
            xs = ((k[:, None] >> np.arange(n)) & 1).astype(float)
            out[start:start + len(k)] = np.einsum("ki,ij,kj->k", xs, Q_raw, xs) + self.offset
        return out

    def penalty_gap(self) -> float:
        """min over infeasible x of the QUBO objective, minus f_opt.

        > 0: the QUBO ground state is the constrained optimum (QAOA targets the right answer).
        <= 0: the penalty is too small; some infeasible x is at least as good, so the
              instance is unusable for QAOA at this penalty_scale.
        Scale-invariant in sign; compare the margin to the spread of f over feasible x."""
        n = self.Q.shape[0]
        e = self.qubo_energies()
        weights = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).sum(axis=1)
        # on feasible x the penalty is zero, so the QUBO objective there is f(x)
        return float(e[weights != self.k].min() - e[weights == self.k].min())

    def normalized_score(self, x) -> float:
        """Score of one portfolio, (f_worst - f(x)) / (f_worst - f_opt): 1 = optimum,
        0 = worst feasible portfolio, nan if x is infeasible. Offset- and scale-free.

        Not the distribution metric q of qaoa_common.metrics, whose 0 is uniform random
        sampling of feasible portfolios (about 0.5 on this score)."""
        if not self.is_feasible(x):
            return float("nan")
        fs = self.feasible_set()
        f_opt, f_worst = fs[0][0], fs[-1][0]
        return (f_worst - self.objective(x)) / (f_worst - f_opt)

    def objective_matrix(self, normalize: bool = True) -> np.ndarray:
        """Symmetric M with x^T M x = f(x) for binary x (the penalty-free objective,
        linear terms on the diagonal). With normalize, divided by max|M|; this only
        sets the gamma scale. Used as the cost of the XY-mixer ansatz, which never
        leaves the feasible subspace, so the penalty would only add a constant there."""
        obj = self.qp.objective
        M = obj.quadratic.to_array(symmetric=True) + np.diag(obj.linear.to_array())
        if abs(obj.constant) > 0:
            raise ValueError("objective has a constant term; x^T M x would not equal f(x)")
        return M / np.abs(M).max() if normalize else M


def build_portfolio(mu, sigma, lam: float = 0.5, k: int = 3,
                    penalty_scale: float = 1.0, normalize: bool = False) -> PortfolioInstance:
    qp = portfolio_program(mu, sigma, lam, k)
    P = penalty_weight(mu, sigma, lam, penalty_scale)
    qubo = EqualityToPenalty(penalty=P).convert(qp)
    Q, const = qubo_matrix(qubo)
    scale = 1.0
    if normalize:
        scale = 1.0 / np.abs(Q).max()
        Q = Q * scale
    return PortfolioInstance(qp=qp, qubo=qubo, Q=Q, offset=const, scale=scale, penalty=P, k=k)


def build_qubo(mu, sigma, lam: float = 0.5, k: int = 3, normalize: bool = False,
               penalty_scale: float = 1.0) -> np.ndarray:
    """Backward-compatible: the QUBO matrix only (offset P*k^2 dropped). Prefer build_portfolio."""
    return build_portfolio(mu, sigma, lam, k, penalty_scale, normalize).Q


def brute_force_optimal(Q: np.ndarray, k: int) -> tuple[float, np.ndarray]:
    """Backward-compatible: min x^T Q x over sum(x) = k (QUBO energy, includes -P*k^2).
    For reporting use PortfolioInstance.optimum(), which returns f(x)."""
    n = len(Q)
    best_e, best_x = float("inf"), None
    for idx in combinations(range(n), k):
        x = np.zeros(n, dtype=int)
        x[list(idx)] = 1
        e = float(x @ Q @ x)
        if e < best_e:
            best_e, best_x = e, x.copy()
    return best_e, best_x


def synthetic_instance(seed: int = 42, n: int = 6, k: int = 3, lam: float = 0.5,
                       normalize: bool = False, penalty_scale: float = 1.0):
    """Reproducible synthetic instance. Returns (Q, mu, sigma, tickers) as before."""
    rng = np.random.default_rng(seed)
    tickers = [f"A{i}" for i in range(n)]
    mu = rng.uniform(0.05, 0.35, size=n)
    L = rng.standard_normal((n, n)) * 0.1
    sigma = L @ L.T + np.diag(rng.uniform(0.02, 0.08, size=n))
    Q = build_qubo(mu, sigma, lam=lam, k=k, normalize=normalize, penalty_scale=penalty_scale)
    return Q, mu, sigma, tickers
