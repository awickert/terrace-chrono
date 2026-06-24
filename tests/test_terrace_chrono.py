"""
Tests for TerraceChrono and OSLSurface.

Uses a constant production scheme to avoid network calls and keep tests fast.
MonteCarloSimulator and JointSimulator are imported from hidy-depth-profile.
"""
import numpy as np
import pytest

from hidy_depth_profile.settings import ProfileSettings, _DistParam


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_settings(concentrations, depths, n_solutions=300):
    s = ProfileSettings()
    s.latitude = 46.4
    s.longitude = -91.7
    s.elevation = 345.0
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
    s.mc_confidence_mode              = "sigma"
    s.mc_confidence_value             = 2.0
    s.mc_n_solutions                  = n_solutions
    return s


_CONC_OLD = [90000.0, 63000.0, 44000.0]
_CONC_YNG = [45000.0, 31000.0, 22000.0]
_DEPTHS_A  = [2.5, 32.5, 62.5]
_DEPTHS_B  = [5.0, 35.0, 65.0]


# ---------------------------------------------------------------------------
# TerraceChrono
# ---------------------------------------------------------------------------

class TestTerraceChrono:

    @pytest.fixture(scope="class")
    def surfaces(self):
        from hidy_depth_profile.simulator import MonteCarloSimulator
        r_old   = MonteCarloSimulator(_make_settings(_CONC_OLD, _DEPTHS_A, 400)).run(seed=1)
        r_young = MonteCarloSimulator(_make_settings(_CONC_YNG, _DEPTHS_A, 400)).run(seed=2)
        return r_old, r_young

    def test_ordering_respected(self, surfaces):
        from terrace_chrono import TerraceChrono
        r_old, r_young = surfaces
        tc = TerraceChrono(
            surfaces={"OLD": r_old, "YOUNG": r_young},
            ordering_constraints=[("OLD", "YOUNG")],
        )
        result = tc.constrain(n_draws=500, seed=99)
        assert np.all(result.ages["OLD"] > result.ages["YOUNG"])

    def test_n_accepted(self, surfaces):
        from terrace_chrono import TerraceChrono
        r_old, r_young = surfaces
        tc = TerraceChrono(
            surfaces={"OLD": r_old, "YOUNG": r_young},
            ordering_constraints=[("OLD", "YOUNG")],
        )
        result = tc.constrain(n_draws=500, seed=99)
        assert result.n_accepted == 500

    def test_unknown_name_raises(self, surfaces):
        from terrace_chrono import TerraceChrono
        r_old, r_young = surfaces
        with pytest.raises(ValueError, match="unknown surface"):
            TerraceChrono(
                surfaces={"OLD": r_old, "YOUNG": r_young},
                ordering_constraints=[("OLD", "TYPO")],
            )

    def test_summary_returns_finite_values(self, surfaces):
        from terrace_chrono import TerraceChrono
        r_old, r_young = surfaces
        tc = TerraceChrono(
            surfaces={"OLD": r_old, "YOUNG": r_young},
            ordering_constraints=[("OLD", "YOUNG")],
        )
        result = tc.constrain(n_draws=300, seed=55)
        s = result.summary()
        for name in ("OLD", "YOUNG"):
            assert np.isfinite(s[name]["map_ka"])
            assert np.isfinite(s[name]["sigma2_minus_ka"])
            assert np.isfinite(s[name]["sigma2_plus_ka"])

    def test_joint_result_usable_in_terrace_chrono(self):
        from hidy_depth_profile.joint_simulator import JointSimulator
        from hidy_depth_profile.simulator import MonteCarloSimulator
        from terrace_chrono import TerraceChrono

        r_old = MonteCarloSimulator(_make_settings(_CONC_OLD, _DEPTHS_A, 300)).run(seed=5)
        sA = _make_settings(_CONC_YNG, _DEPTHS_A, 300)
        sB = _make_settings(_CONC_YNG, _DEPTHS_B, 300)
        r_joint = JointSimulator({"A": sA, "B": sB}).run(seed=6)

        tc = TerraceChrono(
            surfaces={"OLD": r_old, "YOUNG_GROUP": r_joint},
            ordering_constraints=[("OLD", "YOUNG_GROUP")],
        )
        result = tc.constrain(n_draws=300, seed=77)
        assert np.all(result.ages["OLD"] > result.ages["YOUNG_GROUP"])
        assert result.n_accepted == 300


# ---------------------------------------------------------------------------
# OSLSurface
# ---------------------------------------------------------------------------

class TestOSLSurface:

    def test_age_attribute_shape(self):
        from terrace_chrono import OSLSurface
        surf = OSLSurface(mean_yr=17000, sigma_yr=900, n_pool=5000, seed=1)
        assert surf.age.shape == (5000,)

    def test_age_mean_close_to_input(self):
        from terrace_chrono import OSLSurface
        surf = OSLSurface(mean_yr=17000, sigma_yr=900, n_pool=100_000, seed=2)
        assert abs(surf.age.mean() - 17000) < 50

    def test_usable_in_terrace_chrono(self):
        from hidy_depth_profile.simulator import MonteCarloSimulator
        from terrace_chrono import OSLSurface, TerraceChrono

        utf = OSLSurface(mean_yr=17000, sigma_yr=900, seed=3)
        r = MonteCarloSimulator(_make_settings(_CONC_OLD, _DEPTHS_A, 300)).run(seed=4)

        tc = TerraceChrono(
            surfaces={"UTF": utf, "LTF": r},
            ordering_constraints=[("UTF", "LTF")],
        )
        result = tc.constrain(n_draws=300, seed=5)
        assert result.n_accepted == 300
        assert np.all(result.ages["UTF"] > result.ages["LTF"])

    def test_osl_surface_tightens_upper_tail(self):
        from hidy_depth_profile.simulator import MonteCarloSimulator
        from terrace_chrono import OSLSurface, TerraceChrono

        utf = OSLSurface(mean_yr=15000, sigma_yr=200, n_pool=100_000, seed=6)
        r = MonteCarloSimulator(_make_settings(_CONC_OLD, _DEPTHS_A, 500)).run(seed=7)

        tc = TerraceChrono(
            surfaces={"UTF": utf, "LTF": r},
            ordering_constraints=[("UTF", "LTF")],
        )
        result = tc.constrain(n_draws=300, seed=8)
        assert np.all(result.ages["LTF"] < 15000 + 4 * 200)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def test_importable_from_top_level():
    from terrace_chrono import TerraceChrono, TerraChronoResult, OSLSurface
    assert TerraceChrono is not None
    assert TerraChronoResult is not None
    assert OSLSurface is not None
