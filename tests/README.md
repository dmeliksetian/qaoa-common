# qaoa_common test suite (0.6.3)

Run from the qaoa-common repo root.

## pyproject.toml additions

```toml
[project.optional-dependencies]
test = ["pytest>=8", "pandas"]

[tool.pytest.ini_options]
testpaths = ["tests"]
filterwarnings = ["error::DeprecationWarning"]
```

`filterwarnings` turns any deprecation warning from Qiskit or qiskit-opt-mapper into a failure, so API drift shows up when the environment is upgraded.

## Run

```bash
pip install -e ".[test]"
pytest            # or: pytest -q, pytest tests/test_circuit.py -v
```

## What it covers (176 tests, about 10 to 15 s)

Added 2026-11-23: `qubo_energies()` matches the QUBO program on all 64 states, including when chunked; `penalty_gap()` matches a brute-force computation; it is positive at the full penalty, negative as the penalty vanishes, and identical with and without normalization.


| File | Checks |
|---|---|
| `test_qubo.py` | Q equals the 0.1.x closed form (n=4/6/8, 3 seeds, penalty_scale 1 and 0.01, normalized); offset = P*k^2; (x^TQx)/scale + offset = QUBO objective on every x; = f(x) on every feasible x; optimum matches brute force; normalized_score() is 1 at the optimum, 0 at the worst feasible, NaN if infeasible, and unchanged by penalty scale or normalization; quality() is gone; objective_matrix() gives x^TMx = f(x), normalized to max 1; bad k, asymmetric sigma and wrong shapes are rejected |
| `test_circuit.py` | **Cost layer = exp(-i*gamma*x^TQx)** up to a global phase (n=3 to 6, 3 seeds); qubo_to_ising diagonal + offset = x^TQx; unmeasured output, gate set, one rzz per pair per layer, parameter order; matrix / PortfolioInstance / QUBO program give the same state; constrained, spin-variable and higher-order programs rejected; bind_params length checks; measure_all gives one `meas` register; folding keeps the unitary, multiplies rzz by the scale and rejects unbound, measured or even-scale input |
| `test_figures.py` | Landscape panel count, difference label, shape and best_params checks; metric bars' 0 to 1 axis and distinct colors; legacy AR wrapper; ZNE warns when the curve and e_zne disagree and not when they match; Richardson passes through the points; .pdf and .png files written |
| `test_instances.py` | market_data keeps the requested ticker order (against yfinance's alphabetical columns), rejects duplicates and missing tickers; JSON round trip is exact; assets() follows qubit order; shape and schema checks; unknown names raise; every stored instance's QUBO optimum equals the optimum of its legacy matrix; every stored instance's Q, penalty, offset and Ising operator equal their closed forms |
| `test_metrics.py` | Qiskit bit order (rightmost = qubit 0); hex keys and pooling; too-wide and multi-register keys rejected; q = 0 for uniform feasible and 1 at the optimum; q unchanged by penalty, offset and normalization; no feasible shots; shots override; degenerate optimum rejected; q_se matches the resampling spread; MDE scales as 1/sqrt(shots) and 1/sqrt(feasibility); probabilities match the large-shot limit |
| `test_provenance.py` | the version is the checkout's pyproject version (not the install metadata); commit and dirty flag match git |
| `test_executor.py` | template checks (unmeasured or bound templates rejected); LocalExecutor counts match the exact distribution (total variation < 0.02); seeded runs repeat; on a coupling-limited device every bound point keeps the compiled layout and 2Q count |
| `test_optimize.py` | ring_pairs; W-pair start is uniform over 2^(n/2) states of weight n/2 with one 1 per pair; the XY circuit conserves Hamming weight (p=1, 2), has one RXX+RYY per ring edge per layer, uses the normalized penalty-free objective, and beta has period 2*pi (not pi); **simulator = circuit** (fidelity 1) for both mixers, p=1 to 3, other starts and raw matrices; optimizer is seed-deterministic, keeps beta >= margin from k*pi/2, gives feasibility 1 and q > 0.2 on the XY ring, and the q objective agrees with the energy objective there; a best point on a search bound is listed in at_bound with a RuntimeWarning; grid is gamma-major, takes one half-width or a (gamma, beta) pair, and its circuits are bound and measured with one register |
| `test_baselines.py` | random feasible portfolios have k ones; SA finds the brute-force optimum and stays feasible (relative and absolute temperatures); seeded runs repeat; relative temperatures make SA scale-free; random search is feasible and bounded by the optimum |

Verified on 2026-11-23 against the reference modules in `projects/qaoa-common-0.2.0/` (qiskit 2.6.2, qiskit-optimization 0.6.1, Python 3.13): 69 passed, with DeprecationWarning as error.

The circuit phase test is the guard against the 0.1.x bug: on the old builder it fails for every case.
