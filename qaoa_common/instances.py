"""
Portfolio instances: problem data (tickers, mu, Sigma, lam, k, penalty) stored once,
QUBO derived on demand with build_portfolio. One JSON file per instance.

Qubit i is tickers[i], always. The legacy (pre-0.3) files stored only Q; their
matrix is kept in `legacy_Q` so earlier runs stay reproducible.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .qubo import PortfolioInstance, build_portfolio

SCHEMA = 1
DEFAULT_START, DEFAULT_END = "2019-01-01", "2024-01-01"
DATA_DIR = Path(__file__).parent / "data" / "instances"


def market_data(tickers, start: str = DEFAULT_START, end: str = DEFAULT_END):
    """Annualised mean log return mu and Ledoit-Wolf covariance Sigma from daily
    adjusted closes, in the order the tickers are given. Returns (mu, sigma, source)."""
    import yfinance as yf
    from sklearn.covariance import LedoitWolf

    tickers = list(tickers)
    if len(set(tickers)) != len(tickers):
        raise ValueError(f"duplicate tickers: {tickers}")
    px = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)["Adj Close"]
    missing = sorted(set(tickers) - set(px.columns))
    if missing:
        raise ValueError(f"no data for {missing}")
    px = px[tickers]  # yfinance returns columns sorted; restore the requested order
    lr = np.log(px / px.shift(1)).dropna()
    # Annualise with 252 trading days per year. Daily log returns add over time, and for
    # independent days so do variances and covariances, so both scale by 252.
    # A common factor on mu and Sigma scales the whole QUBO (penalty included), so it
    # leaves the optimum and feasibility unchanged; it sets the scale of Q, and with it gamma.
    mu = lr.mean().to_numpy() * 252
    sigma = LedoitWolf().fit(lr.to_numpy()).covariance_ * 252
    source = {"provider": "yfinance", "field": "Adj Close", "start": start, "end": end,
              "first_day": str(lr.index[0].date()), "last_day": str(lr.index[-1].date()),
              "n_days": int(len(lr))}
    return mu, sigma, source


@dataclass(frozen=True, eq=False)
class Instance:
    name: str
    tickers: tuple
    mu: np.ndarray
    sigma: np.ndarray
    k: int
    lam: float = 0.5
    penalty_scale: float = 1.0
    normalize: bool = False
    source: dict = field(default_factory=dict)
    legacy_Q: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.tickers)
        if np.shape(self.mu) != (n,) or np.shape(self.sigma) != (n, n):
            raise ValueError(f"{self.name}: mu/sigma shapes do not match {n} tickers")

    @property
    def n(self) -> int:
        return len(self.tickers)

    def portfolio(self) -> PortfolioInstance:
        return build_portfolio(self.mu, self.sigma, self.lam, self.k,
                               self.penalty_scale, self.normalize)

    def assets(self, x) -> list[str]:
        """Ticker names of the selected assets (x[i] = 1 means tickers[i])."""
        return [t for t, b in zip(self.tickers, np.asarray(x)) if b]


def from_market(name, tickers, k, lam=0.5, penalty_scale=1.0, normalize=False,
                start=DEFAULT_START, end=DEFAULT_END) -> Instance:
    mu, sigma, source = market_data(tickers, start, end)
    return Instance(name, tuple(tickers), mu, sigma, k, lam, penalty_scale, normalize, source)


def save_instance(inst: Instance, path) -> Path:
    path = Path(path)
    d = {"schema": SCHEMA, "name": inst.name, "tickers": list(inst.tickers), "k": inst.k,
         "lam": inst.lam, "penalty_scale": inst.penalty_scale, "normalize": inst.normalize,
         "mu": inst.mu.tolist(), "sigma": inst.sigma.tolist(), "source": inst.source}
    if inst.legacy_Q is not None:
        d["legacy_Q"] = np.asarray(inst.legacy_Q).tolist()
    path.write_text(json.dumps(d, indent=1))
    return path


def load_instance(path) -> Instance:
    d = json.loads(Path(path).read_text())
    if d.get("schema") != SCHEMA:
        raise ValueError(f"{path}: unsupported schema {d.get('schema')}")
    lq = d.get("legacy_Q")
    return Instance(d["name"], tuple(d["tickers"]), np.array(d["mu"]), np.array(d["sigma"]),
                    int(d["k"]), float(d["lam"]), float(d["penalty_scale"]), bool(d["normalize"]),
                    d.get("source", {}), None if lq is None else np.array(lq))


def get_instance(name: str) -> Instance:
    """Load a stored instance by name from the package data directory."""
    path = DATA_DIR / f"{name}.json"
    if not path.exists():
        raise KeyError(f"unknown instance {name!r}; known: {list_instances()}")
    return load_instance(path)


def list_instances() -> list[str]:
    return sorted(p.stem for p in DATA_DIR.glob("*.json"))
