"""Tests for the XY-ring ansatz (circuit.py) and qaoa_common.optimize: start states,
weight conservation, simulator == circuit, optimizer, grid builder."""
import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qaoa_common import (QAOASimulator, Scorer, basis_start, bind_params, build_portfolio,
                         build_qaoa_circuit, cost_matrix, grid, grid_circuits,
                         optimize_params, ring_pairs, synthetic_instance, wpair_start)


@pytest.fixture
def pf6():
    _, mu, sigma, _ = synthetic_instance(seed=3, n=6, k=3)
    return build_portfolio(mu, sigma, 0.5, 3)


def fidelity(a, b):
    return abs(np.vdot(a, b)) ** 2


# ── start states ─────────────────────────────────────────────────────────────

def test_ring_pairs():
    assert ring_pairs(6) == [(0, 1), (2, 3), (4, 5)]
    assert ring_pairs(6, offset=1) == [(1, 2), (3, 4), (5, 0)]
    with pytest.raises(ValueError):
        ring_pairs(5)


@pytest.mark.parametrize("n", [4, 6, 8])
def test_wpair_start_is_uniform_over_2_to_n_over_2_feasible_states(n):
    P = Statevector(wpair_start(n)).probabilities()
    weights = np.array([bin(i).count("1") for i in range(2 ** n)])
    support = np.flatnonzero(P > 1e-12)
    assert len(support) == 2 ** (n // 2)
    assert np.all(weights[support] == n // 2)
    np.testing.assert_allclose(P[support], 2.0 ** (-n // 2))
    # each pair holds exactly one 1
    for a, b in ring_pairs(n):
        assert np.all(((support >> a) & 1) + ((support >> b) & 1) == 1)


def test_wpair_start_rejects_bad_pairs():
    with pytest.raises(ValueError):
        wpair_start(4, [(0, 1), (1, 2)])


# ── XY-ring circuit ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("p", [1, 2])
def test_xy_circuit_conserves_hamming_weight(pf6, p):
    qc = build_qaoa_circuit(pf6, p=p, mixer="xy_ring")
    rng = np.random.default_rng(p)
    weights = np.array([bin(i).count("1") for i in range(64)])
    for _ in range(3):
        P = Statevector(bind_params(qc, rng.uniform(0, 6, p), rng.uniform(0, 6, p))).probabilities()
        assert P[weights != 3].sum() < 1e-12


def test_xy_circuit_shape_and_parameters(pf6):
    qc = build_qaoa_circuit(pf6, p=2, mixer="xy_ring")
    ops = qc.count_ops()
    assert qc.num_clbits == 0
    assert ops["rxx"] == ops["ryy"] == 2 * 6          # one RXX+RYY per ring edge per layer
    assert ops["cx"] == 3                              # W-pair preparation
    assert [p.name for p in qc.parameters] == ["β[0]", "β[1]", "γ[0]", "γ[1]"]


def test_xy_uses_penalty_free_normalized_objective(pf6, bits):
    M = cost_matrix(pf6, "xy_ring")
    assert np.isclose(np.abs(M).max(), 1.0)
    xs = bits(6)
    f = np.array([pf6.objective(x) for x in xs])
    np.testing.assert_allclose(np.einsum("ki,ij,kj->k", xs, M, xs) * np.abs(pf6.objective_matrix(False)).max(),
                               f, atol=1e-12)


def test_x_mixer_rejects_start(pf6):
    with pytest.raises(ValueError):
        build_qaoa_circuit(pf6, p=1, mixer="x", start=wpair_start(6))
    with pytest.raises(ValueError):
        build_qaoa_circuit(pf6, p=1, mixer="ring")


def test_xy_beta_period_is_2pi(pf6):
    sim = QAOASimulator.from_problem(pf6, "xy_ring")
    a = sim.probs([0.8], [0.7])
    np.testing.assert_allclose(sim.probs([0.8], [0.7 + 2 * np.pi]), a, atol=1e-12)
    assert np.abs(sim.probs([0.8], [0.7 + np.pi]) - a).max() > 1e-3     # pi is not a period


# ── simulator == circuit ─────────────────────────────────────────────────────

@pytest.mark.parametrize("mixer", ["x", "xy_ring"])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_simulator_matches_circuit(pf6, mixer, p):
    qc = build_qaoa_circuit(pf6, p=p, mixer=mixer)
    sim = QAOASimulator.from_problem(pf6, mixer)
    rng = np.random.default_rng(10 * p + len(mixer))
    for _ in range(3):
        g, b = rng.uniform(0, 2 * np.pi, p), rng.uniform(0, 2 * np.pi, p)
        assert fidelity(Statevector(bind_params(qc, g, b)).data, sim.state(g, b)) > 1 - 1e-10


@pytest.mark.parametrize("start", ["offset1", "basis"])
def test_simulator_matches_circuit_other_starts(pf6, start):
    if start == "offset1":
        qc = build_qaoa_circuit(pf6, p=2, mixer="xy_ring", start=wpair_start(6, ring_pairs(6, 1)))
        sim = QAOASimulator.from_problem(pf6, "xy_ring", start=ring_pairs(6, 1))
    else:
        bits = [1, 0, 1, 0, 1, 0]
        qc = build_qaoa_circuit(pf6, p=2, mixer="xy_ring", start=basis_start(bits))
        sim = QAOASimulator.from_problem(pf6, "xy_ring", start=bits)
    g, b = [0.4, 1.1], [0.9, 2.3]
    assert fidelity(Statevector(bind_params(qc, g, b)).data, sim.state(g, b)) > 1 - 1e-10


def test_x_simulator_on_raw_matrix_matches_circuit(rand_q):
    Q = rand_q(5, 11)
    qc = build_qaoa_circuit(Q, p=2)
    sim = QAOASimulator(Q, "x")
    g, b = [0.3, 0.7], [0.2, 1.4]
    assert fidelity(Statevector(bind_params(qc, g, b)).data, sim.state(g, b)) > 1 - 1e-10


# ── optimizer ────────────────────────────────────────────────────────────────

def test_optimizer_is_deterministic_and_respects_beta_margin(pf6):
    sim = QAOASimulator.from_problem(pf6, "xy_ring")
    sc = Scorer.from_portfolio(pf6)
    r1 = optimize_params(sim, p=1, starts=6, seed=3, scorer=sc)
    r2 = optimize_params(sim, p=1, starts=6, seed=3, scorer=sc)
    assert (r1.gammas, r1.betas, r1.energy) == (r2.gammas, r2.betas, r2.energy)
    b = np.mod(r1.betas[0], np.pi / 2)
    assert min(b, np.pi / 2 - b) >= 0.2 - 1e-9
    assert r1.feas_frac == pytest.approx(1.0)          # XY ring: every outcome feasible
    assert r1.q > 0.2                                  # concentrates well above uniform (q = 0)


def test_optimizer_q_objective_agrees_with_energy_for_xy(pf6):
    sim = QAOASimulator.from_problem(pf6, "xy_ring")
    sc = Scorer.from_portfolio(pf6)
    re = optimize_params(sim, p=1, starts=6, seed=1, scorer=sc)
    rq = optimize_params(sim, p=1, starts=6, seed=1, scorer=sc, objective="q")
    assert re.q == pytest.approx(rq.q, abs=1e-6)


def test_optimizer_x_mixer_runs(pf6):
    sim = QAOASimulator.from_problem(pf6, "x")
    r = optimize_params(sim, p=1, starts=4, seed=0, scorer=Scorer.from_portfolio(pf6),
                        gamma_range=(0.0, 1.0))
    assert 0 <= r.betas[0] <= np.pi and r.feas_frac < 1


def test_optimizer_flags_a_bound(pf6):
    sim = QAOASimulator.from_problem(pf6, "xy_ring")
    with pytest.warns(RuntimeWarning, match="search bound"):
        r = optimize_params(sim, p=1, starts=3, seed=0, gamma_range=(0.0, 0.05))
    assert r.at_bound and r.at_bound[0].startswith("γ[0]")


def test_optimizer_q_needs_scorer(pf6):
    with pytest.raises(ValueError):
        optimize_params(QAOASimulator.from_problem(pf6, "xy_ring"), objective="q")


# ── grid ─────────────────────────────────────────────────────────────────────

def test_grid_order_and_circuits_are_measured(pf6):
    gammas, betas, pts = grid(1.0, 0.5, half_width=0.4, n_points=3)
    assert pts[1] == (gammas[0], betas[1]) and pts[3] == (gammas[1], betas[0])   # gamma-major
    qc = build_qaoa_circuit(pf6, p=1, mixer="xy_ring")
    circs = grid_circuits(qc, pts)
    assert len(circs) == 9
    for c in circs:
        assert c.num_parameters == 0 and c.num_clbits == 6 and len(c.cregs) == 1
    p2 = grid_circuits(build_qaoa_circuit(pf6, p=2, mixer="xy_ring"), [([0.1, 0.2], [0.3, 0.4])])
    assert p2[0].num_parameters == 0


def test_grid_separate_half_widths():
    g1, b1, p1 = grid(1.0, 0.5, half_width=0.4, n_points=5)
    g2, b2, p2 = grid(1.0, 0.5, half_width=(0.4, 0.4), n_points=5)
    assert np.array_equal(g1, g2) and np.array_equal(b1, b2) and p1 == p2
    g, b, _ = grid(1.0, 0.5, half_width=(0.05, 0.4), n_points=5)
    np.testing.assert_allclose([g[0], g[-1], b[0], b[-1]], [0.95, 1.05, 0.1, 0.9])
    with pytest.raises(ValueError):
        grid(1.0, 0.5, half_width=(0.0, 0.4))
