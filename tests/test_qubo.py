"""Tests for qaoa_common.qubo: QUBO construction, offset, objective, normalized score."""
import math

import numpy as np
import pytest

from qaoa_common import (PortfolioInstance, brute_force_optimal, build_portfolio,
                         build_qubo, penalty_weight, synthetic_instance)


def reference_qubo(mu, sigma, lam, k, penalty_scale=1.0):
    """The 0.1.x closed-form QUBO, kept here as the regression reference."""
    n = len(mu)
    P = penalty_scale * (np.abs(mu).sum() + lam * np.abs(sigma).sum())
    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, i] = -mu[i] + lam * sigma[i, i] + P * (1 - 2 * k)
    for i in range(n):
        for j in range(i + 1, n):
            Q[i, j] = Q[j, i] = lam * sigma[i, j] + P
    return Q


@pytest.mark.parametrize("n,k", [(4, 2), (6, 3), (8, 4)])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("penalty_scale", [1.0, 0.01])
def test_matches_closed_form(n, k, seed, penalty_scale):
    _, mu, sigma, _ = synthetic_instance(seed=seed, n=n, k=k)
    Q = build_qubo(mu, sigma, lam=0.5, k=k, penalty_scale=penalty_scale)
    np.testing.assert_allclose(Q, reference_qubo(mu, sigma, 0.5, k, penalty_scale), atol=1e-12)
    np.testing.assert_allclose(Q, Q.T)


def test_normalize_matches_closed_form(portfolio6):
    mu, sigma = portfolio6
    ref = reference_qubo(mu, sigma, 0.5, 3)
    np.testing.assert_allclose(build_qubo(mu, sigma, 0.5, 3, normalize=True),
                               ref / np.abs(ref).max(), atol=1e-12)


def test_offset_is_penalty_times_k_squared(portfolio6):
    mu, sigma = portfolio6
    inst = build_portfolio(mu, sigma, 0.5, 3)
    assert inst.penalty == pytest.approx(penalty_weight(mu, sigma, 0.5))
    assert inst.offset == pytest.approx(inst.penalty * 3 ** 2)


@pytest.mark.parametrize("normalize", [False, True])
def test_qubo_energy_identity(portfolio6, bits, normalize):
    """(x^T Q x)/scale + offset equals the penalised objective for every x."""
    mu, sigma = portfolio6
    inst = build_portfolio(mu, sigma, 0.5, 3, normalize=normalize)
    for x in bits(6):
        lhs = (x @ inst.Q @ x) / inst.scale + inst.offset
        assert lhs == pytest.approx(inst.qubo.objective.evaluate(x), abs=1e-9)


def test_qubo_equals_true_objective_on_feasible(portfolio6, feasible):
    mu, sigma = portfolio6
    inst = build_portfolio(mu, sigma, 0.5, 3)
    for x in feasible(6, 3):
        assert x @ inst.Q @ x + inst.offset == pytest.approx(inst.objective(x), abs=1e-9)
        assert inst.objective(x) == pytest.approx(-mu @ x + 0.5 * x @ sigma @ x)


def test_penalty_scale_scales_penalty(portfolio6):
    mu, sigma = portfolio6
    full = build_portfolio(mu, sigma, 0.5, 3)
    low = build_portfolio(mu, sigma, 0.5, 3, penalty_scale=0.01)
    assert low.penalty == pytest.approx(0.01 * full.penalty)


def test_optimum_matches_brute_force(portfolio6, feasible):
    mu, sigma = portfolio6
    inst = build_portfolio(mu, sigma, 0.5, 3)
    f_opt, x_opt = inst.optimum()
    _, x_bf = brute_force_optimal(inst.Q, 3)
    np.testing.assert_array_equal(x_opt, x_bf)
    assert f_opt == pytest.approx(min(inst.objective(x) for x in feasible(6, 3)))


def test_normalized_score_range(portfolio6):
    mu, sigma = portfolio6
    inst = build_portfolio(mu, sigma, 0.5, 3)
    fs = inst.feasible_set()
    assert len(fs) == math.comb(6, 3)
    assert inst.normalized_score(fs[0][1]) == pytest.approx(1.0)
    assert inst.normalized_score(fs[-1][1]) == pytest.approx(0.0)
    assert all(0.0 <= inst.normalized_score(x) <= 1.0 for _, x in fs)
    assert math.isnan(inst.normalized_score(np.ones(6, dtype=int)))


def test_normalized_score_is_offset_and_scale_free(portfolio6):
    mu, sigma = portfolio6
    a = build_portfolio(mu, sigma, 0.5, 3)
    b = build_portfolio(mu, sigma, 0.5, 3, penalty_scale=0.01, normalize=True)
    for _, x in a.feasible_set():
        assert a.normalized_score(x) == pytest.approx(b.normalized_score(x))


def test_qubo_energies_match_program(portfolio6, bits):
    mu, sigma = portfolio6
    for normalize in (False, True):
        inst = build_portfolio(mu, sigma, 0.5, 3, normalize=normalize)
        e = inst.qubo_energies(chunk=7)                       # small chunk: exercise chunking
        expected = [inst.qubo.objective.evaluate(x) for x in bits(6)]
        np.testing.assert_allclose(e, expected, atol=1e-9)


def test_penalty_gap_brute_force(portfolio6, bits):
    mu, sigma = portfolio6
    inst = build_portfolio(mu, sigma, 0.5, 3, penalty_scale=0.01)
    infeasible = [inst.qubo.objective.evaluate(x) for x in bits(6) if x.sum() != 3]
    assert inst.penalty_gap() == pytest.approx(min(infeasible) - inst.optimum()[0])


def test_penalty_gap_positive_at_full_penalty(portfolio6):
    mu, sigma = portfolio6
    assert build_portfolio(mu, sigma, 0.5, 3).penalty_gap() > 0


def test_penalty_gap_negative_when_penalty_vanishes(portfolio6):
    """With positive returns and almost no penalty, buying everything beats k assets."""
    mu, sigma = portfolio6
    assert build_portfolio(mu, sigma, 0.5, 3, penalty_scale=1e-6).penalty_gap() < 0


def test_penalty_gap_sign_ignores_normalization(portfolio6):
    mu, sigma = portfolio6
    for scale in (1.0, 0.01, 1e-6):
        a = build_portfolio(mu, sigma, 0.5, 3, penalty_scale=scale)
        b = build_portfolio(mu, sigma, 0.5, 3, penalty_scale=scale, normalize=True)
        assert a.penalty_gap() == pytest.approx(b.penalty_gap())


def test_instance_type(portfolio6):
    mu, sigma = portfolio6
    assert isinstance(build_portfolio(mu, sigma, 0.5, 3), PortfolioInstance)


@pytest.mark.parametrize("k", [0, 6, 7])
def test_rejects_bad_k(portfolio6, k):
    mu, sigma = portfolio6
    with pytest.raises(ValueError):
        build_portfolio(mu, sigma, 0.5, k)


def test_rejects_asymmetric_sigma(portfolio6):
    mu, sigma = portfolio6
    bad = sigma.copy()
    bad[0, 1] += 0.1
    with pytest.raises(ValueError):
        build_portfolio(mu, bad, 0.5, 3)


def test_rejects_wrong_sigma_shape(portfolio6):
    mu, sigma = portfolio6
    with pytest.raises(ValueError):
        build_portfolio(mu, sigma[:5, :5], 0.5, 3)


def test_quality_alias_removed(portfolio6):
    mu, sigma = portfolio6
    assert not hasattr(build_portfolio(mu, sigma, 0.5, 3), "quality")


@pytest.mark.parametrize("normalize", [False, True])
def test_objective_matrix_gives_f(portfolio6, bits, normalize):
    """x^T M x = f(x) for every binary x (up to the normalization factor)."""
    mu, sigma = portfolio6
    inst = build_portfolio(mu, sigma, 0.5, 3)
    M = inst.objective_matrix(normalize=normalize)
    raw = inst.objective_matrix(normalize=False)
    xs = bits(6)
    f = np.array([inst.objective(x) for x in xs])
    np.testing.assert_allclose(np.einsum("ki,ij,kj->k", xs, raw, xs), f, atol=1e-12)
    if normalize:
        np.testing.assert_allclose(M * np.abs(raw).max(), raw, atol=1e-15)
        assert np.isclose(np.abs(M).max(), 1.0)
