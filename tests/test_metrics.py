"""Tests for qaoa_common.metrics."""
import numpy as np
import pytest

from qaoa_common import build_portfolio
from qaoa_common.metrics import Scorer, distribution


@pytest.fixture
def pf(portfolio6):
    mu, sigma = portfolio6
    return build_portfolio(mu, sigma, k=3)


@pytest.fixture
def scorer(pf):
    return Scorer.from_portfolio(pf)


def random_counts(n, shots, seed):
    rng = np.random.default_rng(seed)
    c = rng.multinomial(shots, rng.dirichlet(np.full(2 ** n, 0.5)))
    return {format(i, f"0{n}b"): int(v) for i, v in enumerate(c) if v}


def test_bit_order_rightmost_is_qubit0(scorer):
    idx, w, is_shots = distribution({"000111": 5}, 6)
    assert idx.tolist() == [7] and is_shots
    assert scorer.bits(7).tolist() == [1, 1, 1, 0, 0, 0]


def test_key_formats_and_pooling():
    a, b = {"0x7": 2, "000111": 3}, {"000111": 1, "111000": 4}
    idx, w, _ = distribution([a, b], 6)
    assert dict(zip(idx.tolist(), w.tolist())) == {7: 6.0, 56: 4.0}


def test_rejects_too_wide_bitstring():
    with pytest.raises(ValueError):
        distribution({"1000000": 1}, 6)


def test_rejects_multi_register_keys():
    with pytest.raises(ValueError, match="registers"):
        distribution({"01 000111": 3}, 6)


def test_shots_override(scorer):
    one_shot = {format(scorer.x_opt, "06b"): 1}
    assert np.isnan(scorer.stats(one_shot).q_se)            # guessed: probabilities
    s = scorer.stats(one_shot, shots=True)                   # told: one real shot
    assert s.q_se == 0.0 and s.p_opt_feas_se == 0.0
    probs = {format(scorer.x_opt, "06b"): 0.5, "111000": 0.5}
    assert np.isnan(scorer.stats(probs, shots=False).q_se)
    with pytest.raises(ValueError):
        distribution(np.full(64, 1 / 64), 6, shots=True)


def test_rejects_degenerate_optimum():
    e = np.arange(64, dtype=float)
    feas = [i for i in range(64) if bin(i).count("1") == 3]
    e[feas[0]] = e[feas[1]] = -1.0                           # two feasible states tie for best
    with pytest.raises(ValueError, match="degenerate"):
        Scorer(e, 3)


def test_q_endpoints(scorer):
    uniform = scorer.feasible_mask / scorer.feasible_mask.sum()
    assert scorer.stats(uniform).q == pytest.approx(0.0, abs=1e-12)
    delta = np.zeros(64); delta[scorer.x_opt] = 1.0
    s = scorer.stats(delta)
    assert s.q == pytest.approx(1.0) and s.p_opt == 1.0 and s.enrichment == pytest.approx(20.0)
    assert np.isnan(s.q_se)                                    # exact probabilities


def test_q_ignores_penalty_offset_and_scale(pf, portfolio6):
    mu, sigma = portfolio6
    counts = random_counts(6, 4096, 1)
    ref = Scorer.from_portfolio(pf).stats(counts)
    for other in (Scorer.from_Q(pf.Q, 3),
                  Scorer.from_portfolio(build_portfolio(mu, sigma, k=3, penalty_scale=0.01, normalize=True))):
        s = other.stats(counts)
        assert s.q == pytest.approx(ref.q) and s.q_se == pytest.approx(ref.q_se)
        assert s.feas_frac == ref.feas_frac and s.p_opt == ref.p_opt


def test_no_feasible_shots(scorer):
    s = scorer.stats({"111111": 10})
    assert s.feas_frac == 0 and np.isnan(s.q) and s.total == 10


def test_q_se_matches_sampling_spread(scorer):
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.full(64, 0.5))
    qs, ses = [], []
    for _ in range(400):
        c = rng.multinomial(2048, p)
        s = scorer.stats({format(i, "06b"): int(v) for i, v in enumerate(c) if v})
        qs.append(s.q); ses.append(s.q_se)
    assert np.std(qs) == pytest.approx(np.mean(ses), rel=0.1)


def test_mde_scales_with_shots(scorer):
    p = np.random.default_rng(3).dirichlet(np.full(64, 0.5))
    m1, m4 = scorer.q_mde(p, 1024)["mde"], scorer.q_mde(p, 4096)["mde"]
    assert m4 == pytest.approx(m1 / 2)


def test_mde_uses_device_feasibility(scorer):
    p = np.random.default_rng(3).dirichlet(np.full(64, 0.5))
    ideal = scorer.q_mde(p, 1024)
    assert ideal["feas_frac_used"] == ideal["ideal_feas_frac"]
    full, quarter = scorer.q_mde(p, 1024, feas_frac=1.0), scorer.q_mde(p, 1024, feas_frac=0.25)
    assert quarter["mde"] == pytest.approx(2 * full["mde"])  # MDE ~ 1/sqrt(F)
    assert quarter["q"] == full["q"]                         # spread and q still from ideal probs
    with pytest.raises(ValueError):
        scorer.q_mde(p, 1024, feas_frac=0.0)


def test_stats_on_ideal_probs_equal_large_shot_limit(scorer):
    p = np.random.default_rng(4).dirichlet(np.full(64, 0.5))
    counts = {format(i, "06b"): v for i, v in enumerate(np.round(p * 1e9).astype(int)) if v}
    assert scorer.stats(counts).q == pytest.approx(scorer.stats(p).q, abs=1e-6)


def test_q_mde_accepts_feasibility_rounded_above_one():
    import numpy as np
    from qaoa_common import Scorer
    E = np.arange(8, dtype=float)
    sc = Scorer(E, 1)                          # feasible: 001, 010, 100
    probs = np.zeros(8); probs[[1, 2, 4]] = [0.5, 0.3, 0.2 + 2e-16]
    r = sc.q_mde(probs, 1024, 4)
    assert r["ideal_feas_frac"] == 1.0 and r["mde"] > 0
