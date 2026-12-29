"""One-off: convert the legacy instances/*.npz (Q only, mislabelled tickers) into
qaoa_common/data/instances/*.json (tickers, mu, Sigma, lam, k, penalty), keeping each
legacy Q verbatim. Run once from the qaoa-common root; needs network (yfinance).

For each legacy file it re-downloads prices in yfinance's column order (which is the
qubit order the legacy Q was built in), fits legacy_Q = s*(A + P*B) to recover the
penalty, picks penalty_scale/normalize, and records how exactly the rebuild matches.
It refuses to write a file whose qubit order cannot be confirmed.
"""
import json
import sys
from pathlib import Path

import numpy as np

from qaoa_common import brute_force_optimal
from qaoa_common.instances import DATA_DIR, Instance, market_data, save_instance
from qaoa_common.qubo import build_portfolio, penalty_weight

LEGACY = Path("instances")
WINDOWS = [("2019-01-01", "2024-01-01"), ("2020-01-01", "2024-01-01")]


def fit(Ql, mu, sigma, lam, k):
    n = len(mu)
    A = np.diag(-mu) + lam * sigma
    B = np.ones((n, n)) - np.eye(n) + (1 - 2 * k) * np.eye(n)
    (s, t), *_ = np.linalg.lstsq(np.c_[A.ravel(), B.ravel()], Ql.ravel(), rcond=None)
    resid = np.abs(Ql - (s * A + t * B)).max() / np.abs(Ql).max()
    return s, t / s, resid


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache, failed = {}, []
    for f in sorted(LEGACY.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        Ql, k = z["Q"], int(z["k"])
        js = f.with_suffix(".json")
        meta = json.loads(js.read_text()) if js.exists() else {}
        lam = float(meta.get("lam", 0.5))
        order = sorted(str(s) for s in z["variable_names"])   # yfinance column order
        best = None
        for start, end in WINDOWS:                           # first window wins ties
            if (start, end, tuple(order)) not in cache:
                cache[(start, end, tuple(order))] = market_data(order, start, end)
            mu, sigma, src = cache[(start, end, tuple(order))]
            s, P, resid = fit(Ql, mu, sigma, lam, k)
            if best is None or resid < best[-1] - 1e-12:
                best = (mu, sigma, src, s, P, resid)
        mu, sigma, src, s, P, resid = best
        if resid > 1e-3:
            failed.append(f.stem)
            print(f"SKIP {f.stem}: qubit order not confirmed (fit residual {resid:.1e})")
            continue
        ps_fit = P / penalty_weight(mu, sigma, lam, 1.0)
        candidates = {(float(np.round(ps_fit, 4)), nm) for nm in (False, True)}
        if "penalty_scale_vs_standard" in meta:
            candidates.add((float(meta["penalty_scale_vs_standard"]), bool(meta.get("normalized", False))))
        errs = {c: np.abs(build_portfolio(mu, sigma, lam, k, c[0], c[1]).Q - Ql).max() / np.abs(Ql).max()
                for c in candidates}
        (ps, norm), err = min(errs.items(), key=lambda kv: kv[1])
        src = dict(src, legacy_file=f.name, legacy_fit_residual=float(resid),
                   legacy_rebuild_max_rel_err=float(err),
                   legacy_scale_vs_rebuild=float(s if not norm else s / (1 / np.abs(build_portfolio(mu, sigma, lam, k, ps, False).Q).max())))
        inst = Instance(f.stem, tuple(order), mu, sigma, k, lam, ps, norm, src, Ql)
        _, x_new = inst.portfolio().optimum()
        _, x_old = brute_force_optimal(Ql, k)
        assert np.array_equal(x_new, x_old), f"{f.stem}: optimum changed"
        save_instance(inst, DATA_DIR / f"{f.stem}.json")
        print(f"ok   {f.stem:28s} window {src['first_day']}..{src['last_day']}  penalty_scale {ps:g}  "
              f"normalize {norm}  rebuild err {err:.1e}  optimum {inst.assets(x_new)}")
    if failed:
        sys.exit(f"not migrated: {failed}")


if __name__ == "__main__":
    main()
