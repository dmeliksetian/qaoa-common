"""Tests for qaoa_common.instances."""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from qaoa_common import build_portfolio, instances as I, qubo_to_ising


def _fake_yfinance(monkeypatch, prices: pd.DataFrame):
    """yf.download stand-in that, like yfinance, returns columns sorted alphabetically."""
    def download(tickers, **kw):
        cols = sorted(t for t in tickers if t in prices.columns)
        return pd.concat({"Adj Close": prices[cols]}, axis=1)
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=download))


@pytest.fixture
def prices():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2019-01-01", periods=300)
    cols = ["MSFT", "AAPL", "XOM", "JNJ"]          # deliberately not alphabetical
    drift = np.array([0.001, 0.0005, -0.0002, 0.0003])
    r = rng.normal(drift, 0.01, size=(300, 4))
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=days, columns=cols)


def test_market_data_keeps_requested_order(monkeypatch, prices):
    _fake_yfinance(monkeypatch, prices)
    order = ["MSFT", "AAPL", "XOM", "JNJ"]
    mu, sigma, src = I.market_data(order)
    lr = np.log(prices / prices.shift(1)).dropna()
    assert np.allclose(mu, lr[order].mean().to_numpy() * 252)   # mu[i] belongs to order[i]
    assert sigma.shape == (4, 4) and np.allclose(sigma, sigma.T)
    assert src["n_days"] == 299


def test_market_data_rejects_duplicates_and_missing(monkeypatch, prices):
    _fake_yfinance(monkeypatch, prices)
    with pytest.raises(ValueError):
        I.market_data(["AAPL", "AAPL"])
    with pytest.raises(ValueError):
        I.market_data(["AAPL", "TSLA"])


@pytest.fixture
def inst(portfolio6):
    mu, sigma = portfolio6
    return I.Instance("test6", tuple("ABCDEF"), mu, sigma, k=3, penalty_scale=0.5,
                      source={"provider": "synthetic"})


def test_roundtrip_is_exact(inst, tmp_path):
    p = I.save_instance(inst, tmp_path / "x.json")
    back = I.load_instance(p)
    assert back.tickers == inst.tickers and back.k == inst.k
    assert np.array_equal(back.mu, inst.mu) and np.array_equal(back.sigma, inst.sigma)
    assert np.array_equal(back.portfolio().Q, inst.portfolio().Q)


def test_assets_follow_qubit_order(inst):
    f_opt, x = inst.portfolio().optimum()
    assert inst.assets(x) == [t for t, b in zip("ABCDEF", x) if b]


def test_rejects_shape_mismatch(portfolio6):
    mu, sigma = portfolio6
    with pytest.raises(ValueError):
        I.Instance("bad", ("A", "B"), mu, sigma, k=1)


def test_rejects_unknown_schema(tmp_path):
    (tmp_path / "x.json").write_text('{"schema": 99}')
    with pytest.raises(ValueError):
        I.load_instance(tmp_path / "x.json")


def test_unknown_name_lists_known():
    with pytest.raises(KeyError):
        I.get_instance("no-such-instance")


@pytest.mark.parametrize("name", I.list_instances())
def test_stored_instance_is_consistent(name):
    """Every stored instance: the rebuilt QUBO and its legacy Q (if any) have the same optimum."""
    inst = I.get_instance(name)
    pf = inst.portfolio()
    _, x = pf.optimum()
    assert x.sum() == inst.k
    if inst.legacy_Q is not None:
        from qaoa_common import brute_force_optimal
        _, x_legacy = brute_force_optimal(inst.legacy_Q, inst.k)
        assert np.array_equal(x, x_legacy)


@pytest.mark.parametrize("name", I.list_instances())
@pytest.mark.parametrize("normalize", [False, True])
def test_stored_instances_match_closed_form(name, normalize):
    """Q, penalty, offset and the Ising operator of every stored instance equal their closed
    forms. Independent of the modelling package, so it guards any upgrade or replacement of it."""
    inst = I.get_instance(name)
    mu, sigma, n, k, lam = inst.mu, inst.sigma, inst.n, inst.k, inst.lam
    pf = build_portfolio(mu, sigma, lam, k, inst.penalty_scale, normalize)
    P = inst.penalty_scale * (np.abs(mu).sum() + lam * np.abs(sigma).sum())
    Q = lam * sigma + P * np.ones((n, n)) - np.diag(mu + 2 * k * P)
    scale = 1 / np.abs(Q).max() if normalize else 1.0
    np.testing.assert_allclose(pf.Q, Q * scale, rtol=0, atol=1e-12 * np.abs(Q * scale).max())
    assert pf.penalty == pytest.approx(P, rel=1e-12)
    assert pf.offset == pytest.approx(P * k ** 2, rel=1e-12)

    # x = (1 - Z)/2: Z_i coefficient -sum_j Q_ij / 2, Z_i Z_j coefficient Q_ij / 2
    for M in (pf.Q, pf.objective_matrix(), inst.legacy_Q):
        op, offset = qubo_to_ising(M)
        terms = {tuple(np.flatnonzero(z)): c for z, c in zip(op.paulis.z, op.coeffs)}
        assert not op.paulis.x.any() and len(terms) == len(op)
        want = {(i,): -M[i].sum() / 2 for i in range(n)}
        want |= {(i, j): M[i, j] / 2 for i in range(n) for j in range(i + 1, n)}
        tol = 1e-12 * np.abs(M).max() * n
        assert all(abs(terms.get(t, 0) - want.get(t, 0)) < tol for t in terms.keys() | want.keys())
        assert offset == pytest.approx((M.sum() + np.trace(M)) / 4, abs=tol * n)
