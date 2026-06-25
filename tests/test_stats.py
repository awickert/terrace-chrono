"""
Tests for terrace_chrono.stats: point estimates, constraint introspection,
and the ¹⁰Be/external consistency check.

A constant production scheme is used so no network calls are made.
"""
import numpy as np
import pytest

from hidy_depth_profile.settings import ProfileSettings, _DistParam

import terrace_chrono as tc


# ---------------------------------------------------------------------------
# Settings helper (mirrors the joint-simulator test fixtures)
# ---------------------------------------------------------------------------

def _make_settings(concentrations, depths, n_solutions=300):
    s = ProfileSettings()
    s.latitude = 56.4977     # Dull, Scotland — whimsical, fully synthetic site
    s.longitude = -3.9956
    s.elevation = 220.0
    s.production_scheme = "constant"
    s.constant_rate = 5.3
    s.production_error = _DistParam("constant", [5.3])
    s.profile_data = {
        "depth":         np.array(depths, dtype=float),
        "thickness":     np.full(len(depths), 5.0),
        "concentration": np.array(concentrations, dtype=float),
        "rel_error":     np.full(len(depths), 0.07),
    }
    s.mc_age                          = _DistParam("uniform", [4000, 25000])
    s.mc_erosion_deposition_rate      = _DistParam("constant", [0.0])
    s.mc_inheritance                  = _DistParam("uniform", [0.0, 20000.0])
    s.mc_neutron_attenuation          = _DistParam("normal",  [160.0, 5.0])
    s.mc_erosion_deposition_threshold = [0.0, 30.0]
    s.density_error                   = _DistParam("uniform", [1.8, 2.3])
    s.muon_percent_error              = 5.0
    s.mc_confidence_mode  = "sigma"
    s.mc_confidence_value = 2.0
    s.mc_n_solutions      = n_solutions
    return s


# Invented concentrations (~13 ka), not derived from any real study.
_CONC_A = [70000.0, 49000.0, 34000.0]
_DEPTHS_A = [2.5, 32.5, 62.5]
_CONC_B = [68000.0, 48000.0, 33500.0]
_DEPTHS_B = [5.0, 35.0, 65.0]


# ---------------------------------------------------------------------------
# hist_map
# ---------------------------------------------------------------------------

class TestHistMap:

    def test_mode_of_unimodal_sample(self):
        rng = np.random.default_rng(0)
        ages = rng.normal(12000, 500, 50_000)
        assert abs(tc.hist_map(ages) - 12000) < 200

    def test_empty_returns_nan(self):
        assert np.isnan(tc.hist_map(np.array([])))

    def test_units_preserved(self):
        # hist_map works in whatever units the input is in
        ages = np.full(1000, 9000.0)
        assert abs(tc.hist_map(ages) - 9000.0) < 1.0


# ---------------------------------------------------------------------------
# map_age
# ---------------------------------------------------------------------------

class TestMapAge:

    def test_prefers_grid_pdf_when_present(self):
        from hidy_depth_profile import MonteCarloSimulator
        r = MonteCarloSimulator(_make_settings(_CONC_A, _DEPTHS_A)).run(seed=1)
        # When pdf_age exists, map_age must equal its grid mode exactly
        assert tc.map_age(r) == pytest.approx(r.pdf_age.map_value)

    def test_histogram_fallback_for_pool(self):
        osl = tc.OSLSurface(16000, 1000, seed=1)
        # No pdf_age → histogram mode of the pool, near the OSL mean
        assert abs(tc.map_age(osl) - 16000) < 300

    def test_raises_without_age_or_pdf(self):
        class Empty:
            pass
        with pytest.raises(TypeError):
            tc.map_age(Empty())


# ---------------------------------------------------------------------------
# iter_constraints
# ---------------------------------------------------------------------------

class TestIterConstraints:

    def test_normalises_singular_and_list_maxes(self):
        s = _make_settings(_CONC_A, _DEPTHS_A)
        s.age_max_constraint  = _DistParam("normal", [12000, 400])
        s.age_max_constraints = [_DistParam("normal", [13000, 500]),
                                 _DistParam("normal", [14000, 600])]
        s.age_min_constraint  = _DistParam("normal", [10000, 300])
        kinds = [k for k, _ in tc.iter_constraints(s)]
        assert kinds.count("max") == 3
        assert kinds.count("min") == 1

    def test_empty_when_unconstrained(self):
        s = _make_settings(_CONC_A, _DEPTHS_A)
        assert tc.iter_constraints(s) == []

    def test_estimate_kind(self):
        s = _make_settings(_CONC_A, _DEPTHS_A)
        s.age_estimate_constraint = _DistParam("normal", [11000, 500])
        assert tc.iter_constraints(s) == [("estimate", s.age_estimate_constraint)]


# ---------------------------------------------------------------------------
# consistency_check
# ---------------------------------------------------------------------------

class TestConsistencyCheck:

    def test_single_profile_reports_each_constraint(self):
        s = _make_settings(_CONC_A, _DEPTHS_A)
        s.age_max_constraint = _DistParam("normal", [12000, 400])
        s.age_min_constraint = _DistParam("normal", [10000, 400])
        cr = tc.consistency_check(s, name="A", seed=1)
        assert cr.name == "A"
        assert len(cr.checks) == 2
        assert {c.kind for c in cr.checks} == {"max", "min"}
        # Each check has a finite pull and σ-ratio
        for c in cr.checks:
            assert np.isfinite(c.pull)
            assert np.isfinite(c.sigma_ratio)

    def test_unconstrained_run_ignores_constraints(self):
        # The MAP reported should match a hand-run unconstrained inversion
        from hidy_depth_profile import MonteCarloSimulator
        s = _make_settings(_CONC_A, _DEPTHS_A)
        s.age_max_constraint = _DistParam("normal", [9000, 200])  # very tight
        cr = tc.consistency_check(s, seed=5)
        r_unc = MonteCarloSimulator(_make_settings(_CONC_A, _DEPTHS_A)).run(seed=5)
        assert cr.map_yr == pytest.approx(tc.hist_map(r_unc.age), rel=0.05)

    def test_joint_collects_constraints_from_all_members(self):
        s1 = _make_settings(_CONC_B, _DEPTHS_B)
        s2 = _make_settings(_CONC_A, _DEPTHS_A)
        s1.age_max_constraint  = _DistParam("normal", [10000, 100])
        s2.age_max_constraints = [_DistParam("normal", [12500, 1500])]
        cr = tc.consistency_check({"T1a": s1, "T1b": s2}, seed=2)
        sources = {c.source for c in cr.checks}
        assert sources == {"T1a", "T1b"}
        assert cr.name == "T1a_T1b"

    def test_flag_thresholds(self):
        c_ok       = tc.ConstraintCheck("max", 12000, 400, pull=0.5, sigma_ratio=0.3)
        c_marginal = tc.ConstraintCheck("max", 12000, 400, pull=1.5, sigma_ratio=0.3)
        c_tension  = tc.ConstraintCheck("max", 12000, 400, pull=-3.0, sigma_ratio=0.3)
        assert c_ok.flag == "OK"
        assert c_marginal.flag == "marginal"
        assert c_tension.flag == "TENSION"

    def test_max_pull_sign(self):
        # A max bound well above the posterior MAP → positive (consistent) pull
        s = _make_settings(_CONC_A, _DEPTHS_A)
        s.age_max_constraint = _DistParam("normal", [20000, 500])
        cr = tc.consistency_check(s, seed=7)
        assert cr.checks[0].pull > 0
