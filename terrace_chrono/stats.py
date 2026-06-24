"""
Statistical utilities shared across terrace_chrono.

Two groups of helpers:

1. Point estimates from sample pools
   ``hist_map`` and ``map_age`` give a single, consistent maximum-a-posteriori
   (MAP) estimator.  ``map_age`` prefers a chronometer's own importance-sampling
   grid PDF (``pdf_age.map_value``, as computed by hidy-depth-profile) when one
   is present, and otherwise falls back to a histogram mode of the accepted
   sample pool (e.g. OSLSurface, TerraChronoResult, PhaseChronoResult).  Using
   one function everywhere removes the small MAP discrepancies that arise from
   binning the raw ``.age`` samples one way in one place and another way
   elsewhere.

2. Consistency check
   ``consistency_check`` re-runs an inversion with all external age constraints
   removed and compares the unconstrained ¹⁰Be posterior against each external
   constraint using the pull statistic

       pull = (boundary − MAP) / sqrt(σ_data² + σ_constraint²)

   A positive pull means the ¹⁰Be data are consistent with the constraint
   (the constraint lies on the permitted side of the posterior); a negative
   pull signals tension.  The ratio σ_constraint / σ_data shows how much
   information the external constraint adds relative to the ¹⁰Be data: a ratio
   below 1 means the constraint is tighter than the data and will dominate the
   constrained posterior.
"""
from __future__ import annotations

import contextlib
import io
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Point estimates
# ---------------------------------------------------------------------------

def hist_map(ages: np.ndarray, n_bins: int = 30) -> float:
    """
    Histogram mode (MAP) of a 1-D sample pool, in the same units as ``ages``.

    Parameters
    ----------
    ages : array-like
        Accepted-sample ages (yr).
    n_bins : int
        Number of histogram bins.  Default 30.

    Returns
    -------
    float
        Centre of the most populated bin, or nan for an empty array.
    """
    arr = np.asarray(ages)
    if arr.size == 0:
        return float("nan")
    counts, edges = np.histogram(arr, bins=n_bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return float(centres[np.argmax(counts)])


def map_age(obj, n_bins: int = 30) -> float:
    """
    Best available MAP age (yr) for any chronometer object.

    If the object exposes a non-None ``pdf_age`` (a hidy-depth-profile
    Results or JointResults), its grid-PDF mode is authoritative and is
    returned directly.  Otherwise the histogram mode of ``obj.age`` is used.

    Parameters
    ----------
    obj : object
        Anything with a ``.age`` array; optionally a ``.pdf_age`` BayesianPDF.
    n_bins : int
        Bin count for the histogram fallback.

    Returns
    -------
    float
        MAP age in years.
    """
    pdf_age = getattr(obj, "pdf_age", None)
    if pdf_age is not None:
        return float(pdf_age.map_value)
    age = getattr(obj, "age", None)
    if age is None:
        raise TypeError(
            f"map_age: object of type {type(obj).__name__} has neither "
            "a pdf_age nor an age attribute"
        )
    return hist_map(age, n_bins=n_bins)


# ---------------------------------------------------------------------------
# Constraint introspection
# ---------------------------------------------------------------------------

def iter_constraints(settings) -> List[Tuple[str, object]]:
    """
    Normalise the singular/list/min/max/estimate age constraints on a
    ProfileSettings into a flat list of ``(kind, _DistParam)`` tuples.

    ``kind`` is one of ``"max"``, ``"min"``, ``"estimate"``.  The singular
    ``age_max_constraint`` and every entry of the ``age_max_constraints`` list
    are both emitted as ``"max"`` records, so callers need not handle the
    singular/plural split themselves.

    Returns
    -------
    list of (str, _DistParam)
    """
    out: List[Tuple[str, object]] = []
    single_max = getattr(settings, "age_max_constraint", None)
    if single_max is not None:
        out.append(("max", single_max))
    for c in (getattr(settings, "age_max_constraints", None) or []):
        out.append(("max", c))
    single_min = getattr(settings, "age_min_constraint", None)
    if single_min is not None:
        out.append(("min", single_min))
    est = getattr(settings, "age_estimate_constraint", None)
    if est is not None:
        out.append(("estimate", est))
    return out


def _strip_age_constraints(settings):
    """Return a deepcopy of ``settings`` with every external age constraint cleared."""
    s = deepcopy(settings)
    s.age_max_constraint      = None
    s.age_max_constraints     = []
    s.age_min_constraint      = None
    s.age_estimate_constraint = None
    return s


# ---------------------------------------------------------------------------
# Consistency check
# ---------------------------------------------------------------------------

@dataclass
class ConstraintCheck:
    """One external constraint tested against the unconstrained ¹⁰Be posterior."""
    kind: str            # "max", "min", or "estimate"
    mu_yr: float         # constraint mean (yr)
    sigma_yr: float      # constraint 1σ (yr)
    pull: float          # (boundary − MAP) signed toward the permitted side, in σ
    sigma_ratio: float   # σ_constraint / σ_data on the relevant side
    source: str = ""     # name of the settings the constraint came from

    @property
    def flag(self) -> str:
        a = abs(self.pull)
        if a < 1.0:
            return "OK"
        if a < 2.0:
            return "marginal"
        return "TENSION"


@dataclass
class ConsistencyResult:
    """
    Result of comparing one surface's unconstrained ¹⁰Be posterior against its
    external age constraints.
    """
    name: str
    map_yr: float
    sigma_plus_yr: float          # MAP → 84.13th percentile (≈ +1σ)
    sigma_minus_yr: float         # 15.87th percentile → MAP (≈ −1σ)
    checks: List[ConstraintCheck] = field(default_factory=list)
    ages: Optional[np.ndarray] = None   # the unconstrained sample pool

    def print_summary(self) -> None:
        print(
            f"\n{self.name}  (¹⁰Be alone: {self.map_yr/1e3:.1f} ka, "
            f"1σ +{self.sigma_plus_yr/1e3:.1f}/−{self.sigma_minus_yr/1e3:.1f} ka)",
            flush=True,
        )
        if not self.checks:
            print("  (no external constraints)", flush=True)
            return
        for c in self.checks:
            src = f" [{c.source}]" if c.source else ""
            print(
                f"  {c.kind:8s}  {c.mu_yr/1e3:.2f}±{c.sigma_yr:.0f} yr   "
                f"pull={c.pull:+.1f}σ   σ_c/σ_data={c.sigma_ratio:.2f}   "
                f"[{c.flag}]{src}",
                flush=True,
            )


def _pull_for(kind: str, mu: float, sigma_c: float,
              map_yr: float, sig_plus: float, sig_minus: float):
    """
    Signed pull and σ-ratio for one constraint.

    For a maximum bound, the permitted side is younger, so a positive pull
    means the boundary lies above the MAP (data consistent).  For a minimum
    bound the sense is reversed.  An estimate is compared on whichever side
    of the MAP it falls.
    """
    if kind == "max":
        sigma_side = sig_plus
        pull = (mu - map_yr) / np.sqrt(sigma_side ** 2 + sigma_c ** 2)
    elif kind == "min":
        sigma_side = sig_minus
        pull = (map_yr - mu) / np.sqrt(sigma_side ** 2 + sigma_c ** 2)
    else:  # estimate: symmetric, use the side facing the constraint mean
        sigma_side = sig_plus if mu >= map_yr else sig_minus
        pull = -abs(mu - map_yr) / np.sqrt(sigma_side ** 2 + sigma_c ** 2)
    ratio = sigma_c / sigma_side if sigma_side > 0 else float("inf")
    return float(pull), float(ratio)


def consistency_check(
    settings: Union[object, Dict[str, object]],
    *,
    name: str = "",
    seed: Optional[int] = None,
    n_bins: int = 30,
    quiet: bool = True,
) -> ConsistencyResult:
    """
    Re-run an inversion without external age constraints and test the
    resulting ¹⁰Be posterior against each constraint via the pull statistic.

    Parameters
    ----------
    settings : ProfileSettings, or dict[name -> ProfileSettings]
        A single profile (MonteCarloSimulator) or a group of profiles to be
        inverted jointly (JointSimulator).  The external constraints tested
        are the union of constraints found on every member.
    name : str
        Label for the surface (used in printed output).  Defaults to the dict
        key joined with "_" for a joint group, or "" for a single profile.
    seed : int or None
        RNG seed, passed to the simulator's ``run``.
    n_bins : int
        Histogram bins for the MAP estimate.
    quiet : bool
        Suppress the simulator's own stdout/stderr while running.

    Returns
    -------
    ConsistencyResult
    """
    # Imports kept local so importing terrace_chrono.stats does not pull in the
    # full simulator stack unless the consistency check is actually used.
    from hidy_depth_profile import MonteCarloSimulator, JointSimulator

    is_joint = isinstance(settings, dict)

    # Collect (source_name, kind, _DistParam) for every external constraint.
    constraint_records: List[Tuple[str, str, object]] = []
    if is_joint:
        if not name:
            name = "_".join(settings.keys())
        for member_name, member_settings in settings.items():
            for kind, dp in iter_constraints(member_settings):
                constraint_records.append((member_name, kind, dp))
    else:
        for kind, dp in iter_constraints(settings):
            constraint_records.append((name, kind, dp))

    # Build and run the unconstrained inversion.  Simulators emit setup output
    # at construction *and* during run, so the quiet wrapper must cover both.
    def _build_and_run():
        if is_joint:
            stripped = {k: _strip_age_constraints(v) for k, v in settings.items()}
            sim = JointSimulator(stripped)
        else:
            sim = MonteCarloSimulator(_strip_age_constraints(settings))
        return sim.run(seed=seed)

    if quiet:
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            result = _build_and_run()
    else:
        result = _build_and_run()

    ages = np.asarray(result.age)
    map_yr   = hist_map(ages, n_bins=n_bins)
    p16      = float(np.percentile(ages, 15.87))
    p84      = float(np.percentile(ages, 84.13))
    sig_plus  = p84 - map_yr
    sig_minus = map_yr - p16

    checks: List[ConstraintCheck] = []
    for source, kind, dp in constraint_records:
        mu, sigma_c = float(dp.parameters[0]), float(dp.parameters[1])
        pull, ratio = _pull_for(kind, mu, sigma_c, map_yr, sig_plus, sig_minus)
        checks.append(ConstraintCheck(
            kind=kind, mu_yr=mu, sigma_yr=sigma_c,
            pull=pull, sigma_ratio=ratio, source=source,
        ))

    return ConsistencyResult(
        name=name,
        map_yr=map_yr,
        sigma_plus_yr=sig_plus,
        sigma_minus_yr=sig_minus,
        checks=checks,
        ages=ages,
    )
