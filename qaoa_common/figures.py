"""
Publication figures: landscape heatmaps, per-condition bar charts, ZNE curve.

Since 0.2.0:
  - labels and titles are arguments (no hard-coded "p=1" or "noisy - ideal");
  - plot_metric_bars replaces the AR-specific bar chart; use it with
    the q of qaoa_common.metrics or feasibility. AR = E/E_opt on x^T Q x is
    inflated by the dropped constant P*k^2 and sits near 1 for any feasible x;
  - plot_zne_curve draws the same extrapolation that produced the ZNE value
    and warns if the two disagree.
For runtime-Estimator ZNE results, qiskit_ibm_runtime.visualization.draw_zne_evs /
draw_zne_extrapolators (needs qiskit-ibm-runtime[visualization]) are the native plots.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np


def _save(fig: plt.Figure, save_path: str | Path | None, close: bool = False) -> None:
    """Save as .pdf and 300-DPI .png next to each other; optionally close the figure."""
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(save_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    if close:
        plt.close(fig)


def plot_landscape(
    grids: Sequence[np.ndarray],
    labels: Sequence[str],
    gammas: np.ndarray,
    betas: np.ndarray,
    gamma_star: float | None = None,
    beta_star: float | None = None,
    best_params: Sequence[tuple[float, float]] | None = None,
    save_path: str | Path | None = None,
    show_diff: bool = True,
    title: str = "QAOA landscape",
    value_label: str = "E(γ, β)",
    diff_label: str | None = None,
    cmap: str = "RdYlBu_r",
    close: bool = False,
) -> plt.Figure:
    """
    Side-by-side heatmaps of 2-D (γ, β) grids (p = 1), one colorbar per panel.

    grids:       arrays of shape (len(gammas), len(betas)), γ along rows.
    gamma_star, beta_star: reference point (e.g. converged optimum), drawn as a star.
    best_params: one (γ, β) per grid, drawn as a cross (e.g. each grid's minimum).
    show_diff:   with exactly two grids, add a panel grids[1] - grids[0].
    diff_label:  colorbar label of that panel; default "<labels[1]> − <labels[0]>".
    value_label: colorbar label of the grid panels, e.g. "E(γ, β)",
                 "feasible fraction", "E_feas / E_opt".
    """
    grids = [np.asarray(g) for g in grids]
    for g in grids:
        if g.shape != (len(gammas), len(betas)):
            raise ValueError(f"grid shape {g.shape} != (len(gammas), len(betas)) "
                             f"= {(len(gammas), len(betas))}")
    if best_params is not None and len(best_params) != len(grids):
        raise ValueError("best_params needs one (gamma, beta) per grid")

    add_diff = show_diff and len(grids) == 2
    n_panels = len(grids) + int(add_diff)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.0 * n_panels, 4.5), sharey=True,
                             constrained_layout=True, squeeze=False)
    axes = axes[0]

    has_star = gamma_star is not None and beta_star is not None
    for idx, (ax, grid, label) in enumerate(zip(axes, grids, labels)):
        im = ax.pcolormesh(betas, gammas, grid, cmap=cmap, shading="nearest")
        fig.colorbar(im, ax=ax, label=value_label, fraction=0.046, pad=0.04)
        if has_star:
            ax.plot(beta_star, gamma_star, "*", color="white", markersize=14,
                    markeredgecolor="black", markeredgewidth=0.8, label="(γ*, β*)")
        if best_params is not None:
            g_b, b_b = best_params[idx]
            ax.plot(b_b, g_b, "x", color="lime", markersize=10, markeredgewidth=2.5,
                    label="grid best")
        ax.set_title(label, fontsize=13)
        ax.set_xlabel("β", fontsize=12)
        if has_star or best_params is not None:
            ax.legend(fontsize=9, loc="upper right")
    axes[0].set_ylabel("γ", fontsize=12)

    if add_diff:
        diff = grids[1] - grids[0]
        abs_max = float(np.abs(diff).max()) or 1.0
        ax = axes[-1]
        im = ax.pcolormesh(betas, gammas, diff, cmap="RdBu_r", vmin=-abs_max, vmax=abs_max,
                           shading="nearest")
        fig.colorbar(im, ax=ax, label=diff_label or f"{labels[1]} − {labels[0]}",
                     fraction=0.046, pad=0.04)
        if has_star:
            ax.plot(beta_star, gamma_star, "*", color="black", markersize=14,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.set_title(f"Difference\n(mean |Δ| = {np.abs(diff).mean():.3g}, "
                     f"max = {abs_max:.3g})", fontsize=13)
        ax.set_xlabel("β", fontsize=12)

    fig.suptitle(title, fontsize=14)
    _save(fig, save_path, close)
    return fig


def plot_metric_bars(
    values: dict[str, float],
    errors: dict[str, float] | None = None,
    ylabel: str = "Solution quality",
    title: str = "Solution quality by condition",
    reference: float | None = None,
    reference_label: str = "",
    ylim: tuple[float, float] | None = (0.0, 1.05),
    save_path: str | Path | None = None,
    close: bool = False,
) -> plt.Figure:
    """
    Bar chart of one metric per condition, with optional error bars and reference line.

    Typical use: q from qaoa_common.metrics (0 = uniform feasible sampling,
    1 = optimum; it can be negative, so pass ylim=None or a wider range), feasibility
    fraction (reference = random baseline), or P(opt | feasible).
    ylim defaults to the full 0..1 range so small differences are not exaggerated;
    pass ylim=None for automatic limits.
    """
    labels = list(values)
    vals = [values[k] for k in labels]
    errs = [errors.get(k, 0.0) for k in labels] if errors else None
    colors = plt.get_cmap("tab10").colors

    fig, ax = plt.subplots(figsize=(max(6.0, 1.2 * len(labels)), 4.0))
    bars = ax.bar(labels, vals, yerr=errs, capsize=4 if errs else 0,
                  color=[colors[i % len(colors)] for i in range(len(labels))])
    if reference is not None:
        ax.axhline(reference, color="black", linewidth=0.8, linestyle="--",
                   label=reference_label or f"reference = {reference:g}")
        ax.legend(fontsize=9)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.3f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)
    if ylim is not None:
        ax.set_ylim(*ylim)
    fig.tight_layout()
    _save(fig, save_path, close)
    return fig


def plot_approximation_ratios(ar_values: dict[str, float],
                              save_path: str | Path | None = None) -> plt.Figure:
    """Kept for old scripts. AR on x^T Q x is inflated by -P*k^2 (near 1 for any
    feasible x); prefer plot_metric_bars with the q of qaoa_common.metrics."""
    return plot_metric_bars(ar_values, ylabel="Approximation ratio",
                            title="Approximation ratio by condition", reference=1.0,
                            reference_label="optimal (AR = 1)", ylim=None,
                            save_path=save_path)


def _extrapolation(scale_factors, values, method: str) -> Callable[[np.ndarray], np.ndarray]:
    x = np.asarray(scale_factors, dtype=float)
    y = np.asarray(values, dtype=float)
    if method == "linear":
        coeffs = np.polyfit(x, y, 1)
    elif method == "richardson":                     # polynomial through all points
        coeffs = np.polyfit(x, y, len(x) - 1)
    elif method == "quadratic":
        coeffs = np.polyfit(x, y, 2)
    else:
        raise ValueError("method must be 'linear', 'quadratic' or 'richardson'")
    return lambda t: np.polyval(coeffs, t)


def plot_zne_curve(
    scale_factors: Sequence[float],
    energies: Sequence[float],
    e_zne: float | None = None,
    e_raw: float | None = None,
    method: str | Callable[[np.ndarray], np.ndarray] = "linear",
    errors: Sequence[float] | None = None,
    ylabel: str = "E(γ*, β*)",
    title: str = "Zero-noise extrapolation",
    save_path: str | Path | None = None,
    close: bool = False,
) -> plt.Figure:
    """
    Measured values vs noise scale factor, the extrapolation curve and its value at 0.

    method: 'linear', 'quadratic', 'richardson' (polynomial through all points),
            or a callable t -> value that reproduces the extrapolation actually used.
    e_zne:  the ZNE value reported elsewhere. If given and it differs from the
            curve at 0, a warning is issued (the figure would contradict the number).
    e_raw:  defaults to the value at scale factor 1, if present.
    """
    fit = method if callable(method) else _extrapolation(scale_factors, energies, method)
    t = np.linspace(0.0, max(scale_factors), 200)
    at_zero = float(np.asarray(fit(np.array([0.0])))[0])
    if e_zne is not None and not np.isclose(e_zne, at_zero, rtol=1e-6, atol=1e-9):
        warnings.warn(f"e_zne={e_zne:.6g} but the '{method}' curve gives {at_zero:.6g} at 0; "
                      "pass the method that produced e_zne", stacklevel=2)
    if e_raw is None and 1 in list(scale_factors):
        e_raw = float(energies[list(scale_factors).index(1)])

    fig, ax = plt.subplots(figsize=(6, 4))
    name = method if isinstance(method, str) else "fit"
    ax.plot(t, fit(t), "--", color="tab:blue", label=f"{name} extrapolation")
    ax.errorbar(scale_factors, energies, yerr=errors, fmt="o", color="tab:blue",
                capsize=4, zorder=5, label="measured")
    ax.scatter([0], [at_zero], marker="*", color="tab:red", s=150, zorder=6,
               label=f"ZNE = {at_zero:.4f}")
    if e_raw is not None:
        ax.axhline(e_raw, color="grey", linewidth=0.8, linestyle=":",
                   label=f"raw (scale 1) = {e_raw:.4f}")
    ax.set_xlabel("noise scale factor", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, save_path, close)
    return fig
