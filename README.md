# qaoa-common

Shared library for the QAOA experiments in
[`qaoa-noise-landscape`](https://github.com/dmeliksetian/qaoa-noise-landscape): the cardinality-constrained portfolio model and
its QUBO, a store of frozen problem instances, solution-quality metrics, classical baselines,
QAOA circuit construction and parameter binding, circuit folding for zero-noise
extrapolation, and plotting. Code that more than one experiment needs lives here, once.

> **0.2.0 corrects the QAOA cost layer.** In 0.1.x, `build_qaoa_circuit` used
> `RZ(γ·Q_ii)` and `RZZ(γ·Q_ij/2)`, which is not the Ising mapping of `xᵀQx`.
> Results made with 0.1.x, including arXiv:2604.19426 v2, used a different
> ansatz. Energies were always scored correctly on `xᵀQx`. See "Changes in 0.2.0".

## Install

```bash
pip install -e .            # library
pip install -e ".[test]"    # plus pytest and pandas
pip install -e ".[market]"  # plus yfinance, scikit-learn and pandas, to build new instances
```

Requires Python 3.12 or later, `numpy`, `qiskit>=2.4,<3`, `qiskit-opt-mapper>=0.2,<0.3`
and `matplotlib`. `requirements-lock.txt` pins a tested environment
(Python 3.13, qiskit 2.6.2): `pip install -r requirements-lock.txt && pip install -e .`

GPU (optional): the lock file pins the CPU build `qiskit-aer`. For NVIDIA GPUs with CUDA 13
(e.g. Blackwell, sm_120), replace it with a `qiskit-aer-gpu` 0.18.4 build that includes
Qiskit/qiskit-aer PR #2540; no such wheel is on PyPI yet. Uninstall `qiskit-aer` first,
since both provide the `qiskit_aer` module.

## Problem model

```python
from qaoa_common import build_portfolio
pf = build_portfolio(mu, sigma, lam=0.5, k=3, penalty_scale=1.0)
```

- `pf.qp`: the constrained problem, min f(x) = −μᵀx + λ xᵀΣx with Σxᵢ = k.
- `pf.qubo`, `pf.Q`: the penalized QUBO, with penalty P = penalty_scale·(Σ|μ| + λΣ|Σ|).
  On feasible x, `xᵀQx = f(x) − P·k²` (`pf.offset = P·k²`).
- `pf.objective(x)`: the true f(x). Report this, not `xᵀQx`. The constant
  −P·k² makes `E/E_opt` close to 1 for any feasible x.
- `pf.normalized_score(x)`: (f_worst − f(x)) / (f_worst − f_opt) for one portfolio, from 0
  (worst feasible) to 1 (optimum), NaN if infeasible. (`quality(x)`, its old name, was
  removed in 0.4.0.)
- `pf.objective_matrix(normalize=True)`: symmetric M with xᵀMx = f(x), the penalty-free
  objective, divided by max|M|. It is the cost of the XY-mixer ansatz.
  For measured counts use the q of [Metrics](#metrics), whose 0 is uniform random sampling.
- `pf.penalty_gap()`: lowest infeasible QUBO energy minus f_opt. It must be > 0
  for QAOA's target (the QUBO ground state) to be the constrained optimum. Check it
  whenever `penalty_scale < 1`.

`build_qubo`, `brute_force_optimal` and `synthetic_instance` are kept for older scripts.

## Circuit conventions

`build_qaoa_circuit(problem, p)` accepts a Q matrix, a `PortfolioInstance` or an
unconstrained `OptimizationProblem`, and returns an **unmeasured** circuit:

- Cost layer: exp(−iγ·xᵀQx) up to a global phase (Ising form via
  qiskit-opt-mapper `to_ising`, x = (1 − Z)/2). Mixer: exp(−iβ·ΣX) = RX(2β).
- Gates `h`, `rx`, `rz`, and one `rzz` per nonzero pair per layer.
- Parameters `γ[0..p−1]`, `β[0..p−1]`. `qc.parameters` orders them all β first, then all γ.
- Little-endian: qubit 0 is the rightmost bit.
- Call `qc.measure_all()` before sampling; pass the circuit unmeasured to an Estimator.

`bind_params(qc, gammas, betas)` binds by name and checks the counts.
`fold_circuit(qc, s)` folds a bound, unmeasured circuit by an odd factor s.

### XY-ring ansatz (constraint-preserving, 0.4.0)

`build_qaoa_circuit(pf, p, mixer="xy_ring", start=None)` keeps every shot feasible:

- Start: `wpair_start(n)`, a product of (|01⟩+|10⟩)/√2 on the ring pairs
  `ring_pairs(n)` = (0,1)(2,3)… (in the instance's qubit
  order). `ring_pairs(n, offset=1)` gives (1,2)…(n−1,0); `basis_start(bits)`
  gives one basis state; any bound circuit on n qubits can be passed as `start`.
- Cost: the same exp(−iγ·xᵀMx) layer on `cost_matrix(pf, "xy_ring")`, the
  penalty-free objective normalized to max|M| = 1. The penalty would only add a
  constant on the feasible subspace. A plain matrix is used as given.
- Mixer: per layer, RXX(β)·RYY(β) = exp(−iβ(XX+YY)/2) on each ring edge
  (i, i+1 mod n), in the order i = 0…n−1. β has period 2π; at β = kπ/2 the
  mixer is a fixed permutation of bitstrings (a SWAP network).
- The X-mixer default is unchanged; `start` is rejected for it.

## Simulation and optimization

`qaoa_common.optimize` (0.4.0):

- `QAOASimulator.from_problem(pf, mixer, start=None)`: exact statevector of the
  same ansatz without building circuits (`state`, `probs`, `expectation`). It
  matches the circuit to fidelity 1 (tested); practical up to n ≈ 20.
- `optimize_params(sim, p, starts=16, seed=0, beta_margin=0.2, scorer=None)`:
  reference point θ0 by multi-start bounded Powell on the exact expected cost.
  It is deterministic for a seed. For the XY ring each β stays at least
  `beta_margin` from kπ/2. With a `Scorer` it also reports q and feasibility;
  `objective="q"` maximizes q instead. `gamma_range` defaults to (0, 2π), suited
  to a cost normalized to max|M| = 1.
- `grid(γ0, β0, half_width, n_points)` (`half_width` one value or a (γ, β) pair)
  and `grid_circuits(qc, points)`: the
  landscape grid, γ-major (the `param_index` order of the grid files), as bound
  and **measured** circuits.

## Executors

`qaoa_common.executor`:

- `Executor.run(template, points, shots) -> ExecResult(counts, job_ids, meta)`. The
  template is the measured, unbound circuit; the executor compiles it **once** and binds
  every (gammas, betas) point to the compiled circuit, so all points share the layout,
  routing and gates. `meta` records the backend, layout, seeds, 2Q count and a hash of
  the compiled circuit (`circuit_hash`), which identifies the compilation in saved
  results.
- `LocalExecutor(noise_model=None, seed=None, backend=None, device="auto", memory_budget=None)`:
  Aer, seeded; density matrix while it fits in memory for noisy runs. `device="auto"`
  uses the GPU when the installed qiskit-aer has one (`"GPU"` requires it, `"CPU"`
  forces the CPU); the density-matrix budget defaults to 24 GB on the GPU and 8 GB on
  the CPU. `meta` records the device. Needs `qiskit-aer` (extra `aer`).
- `ResumableExecutor`: a vendor executor whose jobs outlive the process also has
  `submit(template, points, shots, done=(), on_job=None) -> job_ids` (splits the points
  into jobs deterministically, skips the `done` ones, calls `on_job(job_id, meta)` after
  each submission) and `collect(job_ids, meta) -> ExecResult` (waits; raises on a failed
  or cancelled job). `run()` is submit followed by collect.
- Vendor executors live in the experiment repositories and follow the same interface.

## Instances

An instance is the problem data, not a matrix: tickers, μ, Σ, λ, k, penalty and
normalization. μ and Σ are frozen when the instance is built, so it cannot drift with
data-provider revisions. Qubit i is `tickers[i]`.

```python
from qaoa_common import get_instance, list_instances, from_market, save_instance
inst = get_instance("12asset_lowvol_hires")     # from qaoa_common/data/instances/
pf = inst.portfolio()                           # PortfolioInstance, QUBO built on demand
f_opt, x_opt = pf.optimum()
inst.assets(x_opt)                              # ['AAPL', 'BRK-B', 'MRK', 'MSFT', 'PG', 'WMT']

new = from_market("6asset_example", ["AAPL", "MSFT", "JPM", "XOM", "JNJ", "AMZN"], k=3)
save_instance(new, "6asset_example.json")       # needs the [market] extra
```

- Data: yfinance adjusted closes and daily log returns. μ is annualized ×252, and Σ comes
  from Ledoit–Wolf ×252. `source` records the provider, the requested window, and the actual
  first and last day, because series are trimmed to the shortest ticker history.
- Store: one JSON file per instance (schema 1) in `qaoa_common/data/instances/`.
- Legacy:
  - `scripts/migrate_legacy_instances.py` converted the pre-0.3 `instances/*.npz` files.
  - Each converted instance keeps its original matrix as `legacy_Q`, so earlier runs stay
    reproducible. `source` records how closely the rebuilt QUBO matches it.
  - The legacy files labelled qubits in input-ticker order, while the matrices were built in
    yfinance's alphabetical order. The store uses the correct names.
  - The old `instances/` folder is kept in this release and will be removed in a later one.

Instances used in arXiv:2604.19426 v2 (E* = feasible minimum of the legacy `xᵀQx`):

| Instance | Name | E* (legacy QUBO energy) |
|----------|------|----|
| 6 low-vol   | `6asset_lowvol_hires_unnorm` | −16.885 |
| 8 low-vol   | `8asset_lowvol_hires`        | −46.265 |
| 8 TSLA      | `8asset_tsla_hires`          | −56.563 |
| 12 low-vol  | `12asset_lowvol_hires`       | −156.361 |
| 12 high-vol | `12asset_highvol_hires`      | −264.648 |
| 16 low-vol  | `16asset_lowvol_hires`       | −434.338 |
| 16 high-vol | `16asset_highvol_hires`      | −1134.467 |

Notes on these instances:
- The legacy matrices of the three n ≤ 8 instances in this table are the formula's QUBO
  times a constant (0.94 to 1.008). Only the γ scale differs.
- The high-vol data start on 2021-04-15 (12 assets) and 2021-11-11 (16 assets), the first
  days on which every ticker trades.

Other stored instances:
- `6asset_lowvol_hires`, `8asset_lowvol`, `8asset_tsla`: normalized variants (max |Q| = 1).
- `6asset_lowvol_hires_rerun`: identical in content to `6asset_lowvol_hires_unnorm`.
- `6asset_lowpen_circ`: low penalty (penalty_scale 0.01). Its
  legacy matrix matches the rebuilt QUBO to within 0.09%.

## Metrics

```python
from qaoa_common import Scorer
sc = Scorer.from_portfolio(inst.portfolio())    # or Scorer.from_Q(legacy_Q, k)
s = sc.stats(counts, shots=True)                # counts dict, list of dicts, or probability vector
s.q, s.q_se, s.feas_frac, s.p_opt_feas, s.enrichment
sc.q_mde(ideal_probs, shots=1024, repeats=8, feas_frac=0.6)
```

- `q = (E_unif − E_feas)/(E_unif − E_opt)` over the feasible shots.
  - 0 means the feasible shots look like uniformly random feasible portfolios, and 1 means
    every shot is at the optimum.
  - q is the same for any penalty, offset or normalization.
- Keys are Qiskit bitstrings (rightmost = qubit 0) from a single classical register.
- `q_mde` is the minimum detectable q difference between two points. Pass the feasibility
  expected on the device, because the ideal value understates the MDE.
- `Scorer` raises if the feasible optimum is degenerate, since P(x*) assumes a unique x*.

## Baselines

`qaoa_common.baselines` provides three functions:
- `random_feasible`
- `simulated_annealing`: swap moves inside the feasible set. Temperatures are in units of
  the feasible-energy standard deviation by default; `T_unit=1.0` gives absolute temperatures.
- `random_search`

## Tests

```bash
pytest
```

176 tests. They check:
- the cost layer equals exp(−iγ·xᵀQx)
- instance round trips and qubit order
- metric endpoints and invariances
- standard errors against resampling
- baseline feasibility and scale invariance
- the consistency of every stored instance

See `tests/README.md`.

## Changes in 0.5.0 to 0.6.3

- **qiskit-opt-mapper** replaces the archived qiskit-optimization (0.6.3). Penalties,
  offsets and Ising operators of all stored instances are unchanged.
- **`LocalExecutor` device choice** (0.6.2): `device` ("auto", "CPU", "GPU") and a
  device-dependent default `memory_budget`.
- **New module `executor`** (0.5.0), with the submit/collect interface
  `ResumableExecutor` (0.6.0).
- **`provenance()`** (0.5.0): version, git commit and dirty flag of the running
  qaoa-common, to store with results.
- **`Scorer.q_mde`** no longer rejects an ideal feasibility of 1 + 1e-16 (XY ring).
- **`grid`** takes separate (γ, β) half-widths.

## Changes in 0.4.0

- **XY-ring mixer and W-pair start:** `build_qaoa_circuit(..., mixer="xy_ring", start=...)`,
  `ring_pairs`, `wpair_start`, `basis_start` and `cost_matrix`.
- **`PortfolioInstance.objective_matrix()`.**
- **New module `optimize`:** `QAOASimulator`, `optimize_params`, `grid`, `grid_circuits`
  and `energy_table`.
- **Removed `PortfolioInstance.quality()`** (deprecated in 0.3.0); use `normalized_score()`.
- **Unchanged:** the X-mixer circuit and every result made with it.

## Changes in 0.3.0

- **Instance store (`instances`):** frozen μ/Σ, JSON files shipped with the package, and
  legacy matrices kept.
  - Corrects the asset labels of the legacy files: they listed tickers in input order, but
    the matrices use alphabetical order.
  - The old `instances/` folder stays for now.
- **Shared solution-quality metrics (`metrics`):** the report-definition q with standard
  errors, feasibility, P(x*), enrichment and MDE. Replaces the per-repository implementations.
- **Classical baselines (`baselines`)**, moved from the experiment repositories.
- **`PortfolioInstance.quality()` renamed to `normalized_score()`.** The old name still works,
  with a `DeprecationWarning`, until 0.4.
- Optional `market` extra.

## Changes in 0.2.0

- Corrected cost layer (see the note at the top).
- Circuits are returned unmeasured; `get_params` removed; `fold_circuit` takes
  bound, unmeasured circuits.
- New portfolio model: `PortfolioInstance`, `penalty_scale`, true objective,
  `quality()` (renamed `normalized_score()` in 0.3.0), `penalty_gap()`.
- Figures: `plot_metric_bars`, labels as arguments, and a ZNE plot that draws the
  extrapolation actually used.
- pytest suite.
