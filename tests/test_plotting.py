"""
Tests for terrace_chrono.plotting.plot_age_pdfs.

Uses the Agg backend so no display is required.
"""
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from hidy_depth_profile.settings import _DistParam

import terrace_chrono as tc


@pytest.fixture
def surfaces():
    # Invented ages, not derived from any real study.
    # T-numbers increase with age (T1 = lowest, youngest terrace).
    return {
        "T3": tc.OSLSurface(16000, 1500, seed=1),
        "T2": tc.OSLSurface(13000, 500, seed=2),
        "T1": tc.OSLSurface(11500, 400, seed=3),
    }


def test_returns_fig_and_axes(surfaces):
    fig, axes = tc.plot_age_pdfs(surfaces, order=["T3", "T2", "T1"])
    assert len(axes) == 3
    matplotlib.pyplot.close(fig)


def test_single_surface_axes_is_list():
    fig, axes = tc.plot_age_pdfs({"T1": tc.OSLSurface(15000, 1000, seed=1)})
    assert len(axes) == 1
    matplotlib.pyplot.close(fig)


def test_with_constrained_result(surfaces):
    chrono = tc.TerraceChrono(
        surfaces, [("T3", "T2"), ("T2", "T1")],
    ).constrain(n_draws=2000, seed=4)
    fig, axes = tc.plot_age_pdfs(surfaces, constrained=chrono,
                                 order=["T3", "T2", "T1"])
    assert len(axes) == 3
    matplotlib.pyplot.close(fig)


def test_with_settings_constraints(surfaces):
    fig, axes = tc.plot_age_pdfs(
        surfaces,
        constraints={"T3": [("max", _DistParam("normal", [16000, 1500]))]},
        order=["T3", "T2", "T1"],
    )
    assert len(axes) == 3
    matplotlib.pyplot.close(fig)


def test_constrained_dict_accepted(surfaces):
    ages = {"T3": np.full(1000, 15000.0) + np.random.default_rng(0).normal(0, 100, 1000)}
    fig, axes = tc.plot_age_pdfs(surfaces, constrained=ages,
                                 order=["T3", "T2", "T1"])
    assert len(axes) == 3
    matplotlib.pyplot.close(fig)


def test_bad_constrained_type_raises(surfaces):
    with pytest.raises(TypeError):
        tc.plot_age_pdfs(surfaces, constrained=42)
