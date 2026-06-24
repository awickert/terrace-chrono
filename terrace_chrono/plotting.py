"""
Plotting utilities for terrace chronologies.

``plot_age_pdfs`` produces the stacked-panel figure that recurs for every
terrace site: one row per surface showing, as available,

* the unconstrained age posterior (grey) — the ¹⁰Be grid PDF for a depth
  profile, or a kernel density of the sample pool for any other chronometer;
* external dating constraints (e.g. OSL depositional bounds) drawn as Gaussian
  bells with the forbidden age region shaded;
* the ordering- or phase-constrained posterior (coloured), if a constrained
  result is supplied;
* the MAP age as a dashed vertical line.

The function is deliberately a sensible default rather than an exhaustively
configurable plotter: a site-specific script can still build a bespoke figure
when it needs finer control.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import gaussian_kde, norm

from .stats import hist_map, iter_constraints, map_age


# Default qualitative palette for the constrained posteriors (oldest → youngest).
_DEFAULT_COLORS = ["#C62828", "#7B2D8B", "#1565C0", "#2E7D32",
                   "#EF6C00", "#00838F", "#5D4037"]
_OSL_COLORS = ["#E53935", "#B71C1C"]


def _normalise_constrained(constrained) -> Dict[str, np.ndarray]:
    """Accept a result object with a ``.ages`` dict, or a plain dict, or None."""
    if constrained is None:
        return {}
    ages = getattr(constrained, "ages", None)
    if isinstance(ages, dict):
        return ages
    if isinstance(constrained, dict):
        return constrained
    raise TypeError(
        "constrained must be None, a result with a .ages dict, "
        "or a dict mapping surface name -> age array"
    )


def _constraints_for(spec) -> List[Tuple[str, object]]:
    """Accept a ProfileSettings (introspected) or an explicit (kind, _DistParam) list."""
    if spec is None:
        return []
    if hasattr(spec, "age_max_constraint") or hasattr(spec, "age_min_constraint"):
        return iter_constraints(spec)
    return list(spec)


def _unconstrained_curve(obj, age_ka: np.ndarray):
    """
    Return a normalised (peak = 1) unconstrained density on ``age_ka`` (in ka),
    or None if the object exposes neither a grid PDF nor a usable sample pool.
    """
    pdf_age = getattr(obj, "pdf_age", None)
    if pdf_age is not None:
        bins_ka = np.asarray(pdf_age.bins) / 1e3
        p = np.asarray(pdf_age.pdf)
        return np.interp(age_ka, bins_ka, p, left=0.0, right=0.0)
    age = getattr(obj, "age", None)
    if age is None:
        return None
    arr = np.asarray(age)
    if arr.size < 2 or np.allclose(arr, arr[0]):
        return None
    kde = gaussian_kde(arr / 1e3, bw_method="scott")
    return kde(age_ka)


def plot_age_pdfs(
    surfaces: Dict[str, object],
    constrained=None,
    constraints: Optional[Dict[str, object]] = None,
    *,
    order: Optional[Sequence[str]] = None,
    age_range: Tuple[float, float] = (4.0, 22.0),
    n_points: int = 600,
    colors: Optional[Sequence[str]] = None,
    labels: Optional[Dict[str, str]] = None,
    title: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
):
    """
    Stacked age-PDF panels, one per surface.

    Parameters
    ----------
    surfaces : dict name -> chronometer object
        Each value is a Results, JointResults, OSLSurface, or anything else
        exposing ``.age`` (and optionally ``.pdf_age``).
    constrained : optional
        A TerraChronoResult / PhaseChronoResult (its ``.ages`` dict is used),
        or a dict name -> constrained age array (yr).  Drawn in colour.
    constraints : optional dict name -> ProfileSettings or [(kind, _DistParam)]
        External dating constraints to draw as Gaussian bells with the
        forbidden region shaded.  ProfileSettings are introspected via
        ``iter_constraints``.
    order : sequence of names, optional
        Row order (top → bottom).  Defaults to ``surfaces`` insertion order.
    age_range : (lo, hi) in ka
        X-axis range.
    n_points : int
        Resolution of the plotted curves.
    colors : sequence of colour specs, optional
        One colour per row; cycles if shorter than the number of rows.
    labels : dict name -> str, optional
        Row labels; defaults to the surface name.
    title : str, optional
        Figure suptitle.
    figsize : (w, h), optional
        Defaults to (9, 2.2 × n_rows).

    Returns
    -------
    (fig, axes)
    """
    import matplotlib.pyplot as plt

    names = list(order) if order is not None else list(surfaces.keys())
    n = len(names)
    constrained_ages = _normalise_constrained(constrained)
    constraints = constraints or {}
    colors = list(colors) if colors is not None else _DEFAULT_COLORS
    labels = labels or {}
    if figsize is None:
        figsize = (9, max(2.2 * n, 2.5))

    age_ka = np.linspace(age_range[0], age_range[1], n_points)
    fig, axes = plt.subplots(
        n, 1, figsize=figsize, sharex=True,
        gridspec_kw={"hspace": 0.08},
    )
    if n == 1:
        axes = [axes]

    for row, name in enumerate(names):
        ax = axes[row]
        obj = surfaces[name]
        color = colors[row % len(colors)]

        # --- unconstrained posterior (grey) ---
        unc = _unconstrained_curve(obj, age_ka)
        if unc is not None and np.nanmax(unc) > 0:
            unc_n = unc / np.nanmax(unc)
            ax.fill_between(age_ka, 0, unc_n, color="0.75", alpha=0.55, zorder=2,
                            label="Unconstrained posterior")
            ax.plot(age_ka, unc_n, color="0.55", lw=0.8, zorder=2)

        # --- external constraints (bells + forbidden shading) ---
        clist = _constraints_for(constraints.get(name))
        normal_maxes = [dp for kind, dp in clist
                        if kind == "max" and dp.mode == "normal"]
        if normal_maxes:
            forbidden_start = min(float(dp.parameters[0]) / 1e3 for dp in normal_maxes)
            ax.axvspan(forbidden_start, age_range[1], color="#FFCDD2", zorder=1,
                       label="Older than max constraint")
        normal_mins = [dp for kind, dp in clist
                       if kind == "min" and dp.mode == "normal"]
        if normal_mins:
            forbidden_end = max(float(dp.parameters[0]) / 1e3 for dp in normal_mins)
            ax.axvspan(age_range[0], forbidden_end, color="#FFE0B2", zorder=1,
                       label="Younger than min constraint")

        bell_idx = 0
        for kind, dp in clist:
            if dp.mode != "normal":
                continue
            mu_ka = float(dp.parameters[0]) / 1e3
            sigma_ka = float(dp.parameters[1]) / 1e3
            c_b = _OSL_COLORS[bell_idx % len(_OSL_COLORS)]
            bell = norm.pdf(age_ka, mu_ka, sigma_ka)
            if bell.max() > 0:
                bell_n = bell / bell.max() * 0.60
                ax.fill_between(age_ka, 0, bell_n, color=c_b, alpha=0.30,
                                zorder=3 + bell_idx,
                                label=f"{kind} {mu_ka:.2f} ± {sigma_ka:.2f} ka")
                ax.plot(age_ka, bell_n, color=c_b, lw=1.2, zorder=3 + bell_idx)
            ax.axvline(mu_ka, color=c_b, lw=1.0, ls=":", zorder=3 + bell_idx)
            bell_idx += 1

        # --- constrained posterior (coloured) ---
        map_ka = None
        if name in constrained_ages:
            arr = np.asarray(constrained_ages[name])
            if arr.size >= 2 and not np.allclose(arr, arr[0]):
                kde = gaussian_kde(arr / 1e3, bw_method="scott")
                p_con = kde(age_ka)
                if p_con.max() > 0:
                    p_c_n = p_con / p_con.max()
                    ax.fill_between(age_ka, 0, p_c_n, color=color, alpha=0.55,
                                    zorder=5, label="Constrained posterior")
                    ax.plot(age_ka, p_c_n, color=color, lw=1.5, zorder=5)
                map_ka = hist_map(arr) / 1e3
        if map_ka is None:
            map_ka = map_age(obj) / 1e3

        # --- MAP line ---
        ax.axvline(map_ka, color=color, lw=1.0, ls="--", zorder=6, alpha=0.85)

        ax.set_ylim(0, 1.25)
        ax.set_yticks([])
        ax.set_ylabel(labels.get(name, name), fontsize=10, labelpad=6,
                      rotation=0, ha="right", va="center")
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="x", direction="in", top=False)
        ax.legend(fontsize=7.5, loc="upper right", framealpha=0.85,
                  handlelength=1.2, handletextpad=0.5, borderpad=0.5)

    axes[-1].set_xlabel("Age (ka)", fontsize=11)
    if title:
        axes[0].set_title(title, fontsize=11, pad=8)

    return fig, axes
