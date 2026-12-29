"""Tests for qaoa_common.figures (headless; checks structure, not pixels)."""
import warnings

import numpy as np
import pytest

from qaoa_common import (plot_approximation_ratios, plot_landscape, plot_metric_bars,
                         plot_zne_curve)

GAMMAS = np.linspace(-0.4, 0.4, 7)
BETAS = np.linspace(-0.3, 0.3, 5)


@pytest.fixture
def grids():
    g, b = np.meshgrid(GAMMAS, BETAS, indexing="ij")
    ideal = np.cos(3 * g) * np.sin(4 * b)
    return ideal, 0.7 * ideal + 0.02


def test_landscape_panels_and_labels(grids):
    fig = plot_landscape(list(grids), ["ideal", "hardware"], GAMMAS, BETAS,
                         gamma_star=0.1, beta_star=0.05,
                         best_params=[(0.0, 0.1), (0.1, 0.0)], title="test")
    panels = [ax for ax in fig.axes if ax.get_title()]
    assert len(panels) == 3                                    # two grids + difference
    colorbar_labels = [ax.get_ylabel() for ax in fig.axes]
    assert "hardware − ideal" in colorbar_labels
    assert fig._suptitle.get_text() == "test"


def test_landscape_no_diff_for_three_grids(grids):
    fig = plot_landscape([grids[0]] * 3, ["a", "b", "c"], GAMMAS, BETAS)
    assert len([ax for ax in fig.axes if ax.get_title()]) == 3


def test_landscape_rejects_transposed_grid(grids):
    with pytest.raises(ValueError):
        plot_landscape([grids[0].T], ["x"], GAMMAS, BETAS)


def test_landscape_rejects_wrong_best_params_length(grids):
    with pytest.raises(ValueError):
        plot_landscape(list(grids), ["a", "b"], GAMMAS, BETAS, best_params=[(0, 0)])


def test_metric_bars_defaults():
    vals = {"ideal": 0.94, "device A": 0.81, "device B": 0.62, "device C": 0.70, "device D": 0.66}
    fig = plot_metric_bars(vals, errors={"device A": 0.03}, reference=0.5, reference_label="random")
    ax = fig.axes[0]
    assert ax.get_ylim() == pytest.approx((0.0, 1.05))
    assert len({tuple(p.get_facecolor()) for p in ax.patches}) == len(vals)


def test_legacy_ar_wrapper_runs():
    fig = plot_approximation_ratios({"ideal": 0.9993, "hardware": 0.9991})
    assert fig.axes[0].get_ylabel() == "Approximation ratio"


SF, E = [1, 3, 5], [-0.80, -0.70, -0.62]


def test_zne_no_warning_when_value_matches_curve():
    e_lin = float(np.polyval(np.polyfit(SF, E, 1), 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot_zne_curve(SF, E, e_zne=e_lin, method="linear")


def test_zne_warns_on_method_mismatch():
    e_lin = float(np.polyval(np.polyfit(SF, E, 1), 0.0))
    with pytest.warns(UserWarning, match="richardson"):
        plot_zne_curve(SF, E, e_zne=e_lin, method="richardson")


def test_zne_richardson_passes_through_points():
    fig = plot_zne_curve(SF, E, method="richardson")
    star = fig.axes[0].collections[-1].get_offsets()[0]
    expected = float(np.polyval(np.polyfit(SF, E, 2), 0.0))
    assert star[0] == 0 and star[1] == pytest.approx(expected)


def test_zne_rejects_unknown_method():
    with pytest.raises(ValueError):
        plot_zne_curve(SF, E, method="cubic-spline")


def test_save_writes_pdf_and_png(grids, tmp_path):
    plot_metric_bars({"a": 0.5}, save_path=tmp_path / "bars", close=True)
    plot_landscape([grids[0]], ["a"], GAMMAS, BETAS, save_path=tmp_path / "sub" / "land",
                   close=True)
    assert (tmp_path / "bars.pdf").exists() and (tmp_path / "bars.png").exists()
    assert (tmp_path / "sub" / "land.pdf").exists() and (tmp_path / "sub" / "land.png").exists()
