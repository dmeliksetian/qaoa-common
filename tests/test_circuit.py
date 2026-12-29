"""Tests for qaoa_common.circuit: Ising mapping, circuit shape, binding, folding."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from qiskit_opt_mapper import OptimizationProblem

from qaoa_common import (bind_params, build_portfolio, build_qaoa_circuit, fold_circuit,
                         qubo_to_ising)
from qaoa_common.qubo import qubo_matrix

GAMMA = 0.37


def cost_layer_unitary(qc: QuantumCircuit, gamma: float) -> np.ndarray:
    """Cost layer of a p=1 circuit: bind beta=0 (mixer = I) and undo the H layer."""
    bound = qc.assign_parameters(
        {par: (gamma if par.name.startswith("γ") else 0.0) for par in qc.parameters})
    h = QuantumCircuit(qc.num_qubits)
    h.h(range(qc.num_qubits))
    return Operator(bound).data @ Operator(h).data


@pytest.mark.parametrize("n", [3, 4, 5, 6])
@pytest.mark.parametrize("seed", range(3))
def test_cost_layer_is_exp_minus_i_gamma_xqx(n, seed, rand_q, bits):
    """The core correctness check: U_cost = exp(-i*gamma*x^T Q x) up to a global phase."""
    Q = rand_q(n, 1000 * n + seed)
    U = cost_layer_unitary(build_qaoa_circuit(Q, p=1), GAMMA)
    d = np.diag(U)
    assert np.max(np.abs(U - np.diag(d))) < 1e-10          # diagonal
    xs = bits(n)
    cost = np.einsum("ki,ij,kj->k", xs, Q, xs)
    r = d * np.exp(1j * GAMMA * cost)                      # constant iff phases match
    assert np.max(np.abs(r - r[0])) < 1e-9


def test_qubo_to_ising_diagonal(rand_q, bits):
    Q = rand_q(5, 7)
    op, offset = qubo_to_ising(Q)
    xs = bits(5)
    np.testing.assert_allclose(op.to_matrix().diagonal().real + offset,
                               np.einsum("ki,ij,kj->k", xs, Q, xs), atol=1e-10)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_circuit_shape(p, rand_q):
    n = 6
    qc = build_qaoa_circuit(rand_q(n, 3), p=p)
    ops = qc.count_ops()
    assert qc.num_clbits == 0                                 # unmeasured
    assert ops["rzz"] == p * n * (n - 1) // 2                 # one rzz per pair per layer
    assert ops["rx"] == p * n and ops["h"] == n
    assert set(ops) <= {"h", "rx", "rz", "rzz"}
    assert [par.name for par in qc.parameters] == \
        [f"β[{k}]" for k in range(p)] + [f"γ[{k}]" for k in range(p)]


def test_zero_pairs_are_skipped():
    Q = np.diag([1.0, -2.0, 0.5])
    assert "rzz" not in build_qaoa_circuit(Q, p=1).count_ops()


def test_input_types_give_identical_state(portfolio6):
    mu, sigma = portfolio6
    inst = build_portfolio(mu, sigma, 0.5, 3)
    states = [Statevector(bind_params(build_qaoa_circuit(prob, 2), [0.1, 0.2], [0.3, 0.4]))
              for prob in (inst.Q, inst, inst.qubo)]
    assert states[0].equiv(states[1]) and states[0].equiv(states[2])


def test_constrained_program_rejected(portfolio6):
    mu, sigma = portfolio6
    with pytest.raises(ValueError):
        build_qaoa_circuit(build_portfolio(mu, sigma, 0.5, 3).qp, 1)


def _program(var="binary_var"):
    prob = OptimizationProblem()
    for i in range(3):
        getattr(prob, var)(f"x{i}")
    return prob


def test_non_qubo_programs_rejected():
    """Spin variables and higher-order terms don't fit a Q matrix: refuse, don't drop them."""
    cubic = {3: {("x0", "x1", "x2"): 5.0}}
    objective, constraint, spin = _program(), _program(), _program("spin_var")
    objective.minimize(linear=[1, 2, 3], higher_order=cubic)
    constraint.minimize(linear=[1, 2, 3])
    constraint.higher_order_constraint(higher_order=cubic, sense="==", rhs=5)
    spin.minimize(linear=[1, 2, 3])
    for prob in (objective, constraint, spin):
        with pytest.raises(ValueError):
            build_qaoa_circuit(prob, 1)
        with pytest.raises(ValueError):
            qubo_matrix(prob)


def test_bind_params(rand_q):
    qc = build_qaoa_circuit(rand_q(4, 1), p=2)
    assert bind_params(qc, [0.1, 0.2], [0.3, 0.4]).num_parameters == 0
    with pytest.raises(ValueError):
        bind_params(qc, [0.1], [0.3])
    with pytest.raises(ValueError):
        bind_params(qc, [0.1, 0.2, 0.3], [0.3, 0.4, 0.5])


def test_measure_all_after_build(rand_q):
    qc = build_qaoa_circuit(rand_q(4, 1), p=1)
    qc.measure_all()
    assert [c.name for c in qc.cregs] == ["meas"] and qc.num_clbits == 4


@pytest.mark.parametrize("scale", [1, 3, 5])
def test_fold_preserves_unitary(scale, rand_q):
    qc = bind_params(build_qaoa_circuit(rand_q(4, 2), p=1), [0.3], [0.2])
    folded = fold_circuit(qc, scale)
    assert Operator(folded).equiv(Operator(qc))
    assert folded.count_ops()["rzz"] == scale * qc.count_ops()["rzz"]
    assert folded.num_clbits == 0 and folded.cregs == []


def test_fold_rejects_bad_input(rand_q):
    qc = build_qaoa_circuit(rand_q(4, 2), p=1)
    with pytest.raises(ValueError):
        fold_circuit(qc, 3)                                   # unbound
    bound = bind_params(qc, [0.3], [0.2])
    with pytest.raises(ValueError):
        fold_circuit(bound, 2)                                # even scale
    measured = bound.copy()
    measured.measure_all()
    with pytest.raises(ValueError):
        fold_circuit(measured, 3)                             # measured
