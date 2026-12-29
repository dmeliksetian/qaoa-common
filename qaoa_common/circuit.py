"""
QAOA circuit factory and ZNE gate folding.

Two ansätze share one entry point, build_qaoa_circuit:

- mixer="x" (default): |+>^n start, cost exp(-i*gamma*x^T Q x) on the penalised
  QUBO, mixer exp(-i*beta*sum X). Unchanged since 0.2.0.
- mixer="xy_ring": constraint-preserving. Start is a feasible state (by default
  a product of W pairs (|01>+|10>)/sqrt2 on ring-adjacent qubits), cost is the
  penalty-free objective, mixer is exp(-i*beta*(XX+YY)/2) on each ring edge
  (i, i+1 mod n), applied in the order i = 0..n-1. Hamming weight is conserved,
  so every shot of the ideal circuit is feasible.

Since 0.2.0 the cost layer is exp(-i*gamma*x^T Q x) up to a global phase,
built from the QUBO's Ising form (qiskit-opt-mapper to_ising, x = (1 - Z)/2).
Before 0.2.0 the cost layer used RZ(gamma*Q_ii) and RZZ(gamma*Q_ij/2), which is
not the Ising mapping of Q. Results made with 0.1.x used a different ansatz.

Circuits are returned UNMEASURED. Call measure_all() before sampling;
pass them unmeasured to an Estimator.
"""
from __future__ import annotations

from typing import Union

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import qaoa_ansatz
from qiskit.quantum_info import SparsePauliOp
from qiskit_opt_mapper import OptimizationProblem

from .qubo import PortfolioInstance, check_qubo, qubo_matrix

_BASIS = ["h", "rx", "rz", "rzz"]
MIXERS = ("x", "xy_ring")

Problem = Union[np.ndarray, PortfolioInstance, OptimizationProblem]


def qubo_to_ising(Q: np.ndarray) -> tuple[SparsePauliOp, float]:
    """Ising form of x^T Q x: diag(op) + offset == x^T Q x, with x = (1 - Z)/2."""
    Q = np.asarray(Q, dtype=float)
    n = Q.shape[0]
    qp = OptimizationProblem()
    for i in range(n):
        qp.binary_var(f"x{i}")
    linear = {f"x{i}": float(Q[i, i]) for i in range(n)}
    quadratic = {
        (f"x{i}", f"x{j}"): float(Q[i, j] + Q[j, i])
        for i in range(n) for j in range(i + 1, n)
        if abs(Q[i, j] + Q[j, i]) > 1e-12
    }
    qp.minimize(linear=linear, quadratic=quadratic)
    return qp.to_ising()


def cost_matrix(problem: Problem, mixer: str = "x") -> np.ndarray:
    """The matrix whose x^T Q x the cost layer encodes.

    X mixer: the penalised QUBO (a matrix as given, or PortfolioInstance.Q).
    XY ring: the penalty-free objective, normalized to max|entry| = 1
    (PortfolioInstance.objective_matrix()); a matrix is used as given, so pass
    the objective matrix, not a penalised QUBO, to keep gate angles small."""
    if mixer not in MIXERS:
        raise ValueError(f"mixer must be one of {MIXERS}, got {mixer!r}")
    if isinstance(problem, PortfolioInstance):
        return problem.objective_matrix() if mixer == "xy_ring" else problem.Q
    if isinstance(problem, OptimizationProblem):
        if mixer == "xy_ring":
            raise ValueError("for mixer='xy_ring' pass a PortfolioInstance or an objective matrix")
        check_qubo(problem)
        return qubo_matrix(problem)[0]
    return np.asarray(problem, dtype=float)


def _cost_operator(problem: Problem) -> SparsePauliOp:
    if isinstance(problem, PortfolioInstance):
        return qubo_to_ising(problem.Q)[0]          # uses the (possibly normalized) Q
    if isinstance(problem, OptimizationProblem):
        check_qubo(problem)
        return problem.to_ising()[0]
    return qubo_to_ising(np.asarray(problem))[0]


# ---------------------------------------------------------------------------
# Constraint-preserving start states
# ---------------------------------------------------------------------------

def ring_pairs(n: int, offset: int = 0) -> list[tuple[int, int]]:
    """Ring-adjacent qubit pairs: (0,1)(2,3)... for offset 0, (1,2)(3,4)...(n-1,0)
    for offset 1. The default start uses offset 0 in the
    instance's qubit order. n must be even."""
    if n % 2 or offset not in (0, 1):
        raise ValueError("ring_pairs needs an even n and offset 0 or 1")
    return [((2 * i + offset) % n, (2 * i + 1 + offset) % n) for i in range(n // 2)]


def wpair_start(n: int, pairs=None) -> QuantumCircuit:
    """Product of (|01>+|10>)/sqrt2 on each pair (H a, CX a->b, X b): an equal
    superposition of 2^(n/2) bitstrings, each with exactly n/2 ones."""
    pairs = ring_pairs(n) if pairs is None else [tuple(p) for p in pairs]
    used = [q for pr in pairs for q in pr]
    if sorted(used) != list(range(n)):
        raise ValueError("pairs must cover every qubit exactly once")
    qc = QuantumCircuit(n, name="wpairs")
    for a, b in pairs:
        qc.h(a)
        qc.cx(a, b)
        qc.x(b)
    return qc


def basis_start(bits) -> QuantumCircuit:
    """A single feasible basis state; bits[i] is qubit i."""
    bits = [int(b) for b in bits]
    qc = QuantumCircuit(len(bits), name="basis")
    for i, b in enumerate(bits):
        if b:
            qc.x(i)
    return qc


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------

def build_qaoa_circuit(problem: Problem, p: int = 1, mixer: str = "x",
                       start: QuantumCircuit | None = None) -> QuantumCircuit:
    """
    Parameterised, UNMEASURED QAOA circuit for min x^T Q x, x in {0,1}^n.

    problem: a QUBO (or, for the XY ring, objective) matrix, a PortfolioInstance,
             or an unconstrained OptimizationProblem (X mixer only). See cost_matrix.
    mixer:   "x" (default): |+>^n start, cost exp(-i*gamma*x^T Q x) (up to a
             global phase), mixer RX(2*beta) on every qubit. Gates: h, rx, rz,
             one rzz per nonzero pair. `start` must be None.
             "xy_ring": start = `start` or wpair_start(n) (ring pairs (0,1)(2,3)...),
             same cost layer on cost_matrix(problem, "xy_ring"), mixer
             RXX(beta) RYY(beta) = exp(-i*beta*(XX+YY)/2) on each ring edge
             (i, i+1 mod n) in the order i = 0..n-1. Beta has period 2*pi; at
             beta = k*pi/2 the mixer is a fixed permutation (SWAP network).
    Parameters are named γ[0..p-1] and β[0..p-1]; qc.parameters orders them
    β[0..p-1] then γ[0..p-1]. Qiskit is little-endian (qubit 0 = rightmost bit).
    """
    if mixer not in MIXERS:
        raise ValueError(f"mixer must be one of {MIXERS}, got {mixer!r}")
    if mixer == "x":
        if start is not None:
            raise ValueError("the X mixer starts from |+>^n; `start` applies to mixer='xy_ring'")
        qc = qaoa_ansatz(_cost_operator(problem), reps=p)
        qc = transpile(qc, basis_gates=_BASIS, optimization_level=0)
    else:
        qc = _xy_ring_circuit(cost_matrix(problem, "xy_ring"), p, start)
    names = {par.name for par in qc.parameters}
    expected = {f"γ[{k}]" for k in range(p)} | {f"β[{k}]" for k in range(p)}
    if names != expected:
        raise RuntimeError(f"unexpected parameter names {sorted(names)}")
    return qc


def _xy_ring_circuit(M: np.ndarray, p: int, start: QuantumCircuit | None) -> QuantumCircuit:
    n = M.shape[0]
    if n < 3:
        raise ValueError("the XY ring mixer needs n >= 3")
    start = wpair_start(n) if start is None else start
    if start.num_qubits != n or start.num_parameters:
        raise ValueError("start must be a bound circuit on the same qubits")
    op, _ = qubo_to_ising(M)
    z1, z2 = [], []
    for pauli, coeff in zip(op.paulis, op.coeffs):
        qs = [i for i, z in enumerate(pauli.z) if z]
        (z1 if len(qs) == 1 else z2).append((qs, float(np.real(coeff))))
    gamma, beta = ParameterVector("γ", p), ParameterVector("β", p)
    qc = QuantumCircuit(n)
    qc.compose(start, inplace=True)
    for layer in range(p):
        # cost: exp(-i*gamma*op) = prod RZ(2*c*gamma) RZZ(2*c*gamma) (terms commute)
        for qs, c in z1:
            qc.rz(2 * c * gamma[layer], qs[0])
        for qs, c in z2:
            qc.rzz(2 * c * gamma[layer], qs[0], qs[1])
        # mixer: exp(-i*beta*(XX+YY)/2) per ring edge, edges in a fixed order
        for i in range(n):
            j = (i + 1) % n
            qc.rxx(beta[layer], i, j)
            qc.ryy(beta[layer], i, j)
    return qc


def bind_params(qc: QuantumCircuit, gamma_vals, beta_vals) -> QuantumCircuit:
    """Bind γ[k], β[k] by name. Raises if the counts don't match the circuit's p."""
    p = sum(1 for par in qc.parameters if par.name.startswith("γ"))
    if len(gamma_vals) != p or len(beta_vals) != p:
        raise ValueError(f"need {p} gamma and {p} beta values, "
                         f"got {len(gamma_vals)} and {len(beta_vals)}")
    values = {f"γ[{k}]": float(g) for k, g in enumerate(gamma_vals)}
    values |= {f"β[{k}]": float(b) for k, b in enumerate(beta_vals)}
    return qc.assign_parameters(values)


def fold_circuit(circuit: QuantumCircuit, scale_factor: int) -> QuantumCircuit:
    """
    Global gate folding for ZNE: each gate G becomes G (G^dagger G)^m, with
    scale_factor = 2m + 1 (odd, >= 1). Input and output are bound and unmeasured.
    """
    if scale_factor % 2 == 0 or scale_factor < 1:
        raise ValueError(f"scale_factor must be a positive odd integer, got {scale_factor}")
    if circuit.num_parameters:
        raise ValueError("fold_circuit needs a bound circuit; call bind_params first")
    if any(inst.operation.name == "measure" for inst in circuit.data):
        raise ValueError("fold_circuit needs an unmeasured circuit; add measure_all() after folding")
    if scale_factor == 1:
        return circuit.copy()
    m = (scale_factor - 1) // 2
    folded = circuit.copy_empty_like()
    for inst in circuit.data:
        folded.append(inst)
        if inst.operation.name != "barrier":
            for _ in range(m):
                folded.append(inst.operation.inverse(), inst.qubits)
                folded.append(inst)
    return folded
