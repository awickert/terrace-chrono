"""
Tests for PhaseChrono and PhaseChronoResult.

Uses the same constant-production helper as test_joint_simulator.py.
Concentrations are chosen to produce two clearly separated age clusters
(~18 ka vs ~9 ka) so that phase assignment tests are unambiguous.
"""
import numpy as np
import pytest

from hidy_depth_profile.settings import ProfileSettings, _DistParam


# ---------------------------------------------------------------------------
# Shared helpers (same pattern as test_joint_simulator.py)
# ---------------------------------------------------------------------------

def _make_settings(concentrations, depths, n_solutions=200):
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
    s.mc_confidence_mode              = "sigma"
    s.mc_confidence_value             = 2.0
    s.mc_n_solutions                  = n_solutions
    return s


# Invented concentrations, not derived from any real study.
# Old surfaces (~18 ka): high concentrations
_CONC_OLD_A = [95_000.0, 67_000.0, 47_000.0]
_CONC_OLD_B = [93_000.0, 66_000.0, 46_500.0]
# Young surfaces (~9 ka): roughly half the concentrations
_CONC_YNG_A = [48_000.0, 34_000.0, 24_000.0]
_CONC_YNG_B = [46_000.0, 33_000.0, 23_000.0]
_DEPTHS_A = [2.5, 32.5, 62.5]
_DEPTHS_B = [5.0, 35.0, 65.0]


# ---------------------------------------------------------------------------
# _enumerate_valid_assignments
# ---------------------------------------------------------------------------

class TestEnumerateValidAssignments:

    def test_chain_K3_count(self):
        from terrace_chrono.phase_chrono import _enumerate_valid_assignments
        # 4-surface chain: 0>1>2>3 with K=3 → non-decreasing sequences of
        # length 4 from {0,1,2}: C(4+3-1, 3-1) = C(6,2) = 15
        va = _enumerate_valid_assignments(4, [(0, 1), (1, 2), (2, 3)], 3)
        assert va.shape == (15, 4)

    def test_all_assignments_non_decreasing(self):
        from terrace_chrono.phase_chrono import _enumerate_valid_assignments
        va = _enumerate_valid_assignments(4, [(0, 1), (1, 2), (2, 3)], 3)
        assert np.all(va[:, :-1] <= va[:, 1:])

    def test_no_ordering_gives_all(self):
        # With no ordering constraints every assignment is valid: K^N
        from terrace_chrono.phase_chrono import _enumerate_valid_assignments
        va = _enumerate_valid_assignments(3, [], 2)
        assert len(va) == 2 ** 3   # 8

    def test_K1_single_assignment(self):
        from terrace_chrono.phase_chrono import _enumerate_valid_assignments
        va = _enumerate_valid_assignments(4, [(0, 1), (2, 3)], 1)
        assert len(va) == 1
        assert np.all(va == 0)


# ---------------------------------------------------------------------------
# PhaseChrono construction
# ---------------------------------------------------------------------------

class TestPhaseChronoValidation:

    def test_unknown_surface_raises(self):
        from terrace_chrono.phase_chrono import PhaseChrono
        from terrace_chrono.terrace_chrono import OSLSurface
        s = OSLSurface(14_000, 500, seed=1)
        with pytest.raises(ValueError, match="unknown surface"):
            PhaseChrono(
                surfaces={"A": s},
                elevation_ordering=[("A", "TYPO")],
                n_phases=2,
            )

    def test_zero_phases_raises(self):
        from terrace_chrono.phase_chrono import PhaseChrono
        from terrace_chrono.terrace_chrono import OSLSurface
        s = OSLSurface(14_000, 500, seed=1)
        with pytest.raises(ValueError, match="n_phases"):
            PhaseChrono(surfaces={"A": s}, elevation_ordering=[], n_phases=0)

    def test_sigma_property(self):
        from terrace_chrono.phase_chrono import PhaseChrono
        from terrace_chrono.terrace_chrono import OSLSurface
        s = OSLSurface(14_000, 500, seed=1)
        pc = PhaseChrono(
            surfaces={"A": s},
            elevation_ordering=[],
            n_phases=2,
            within_phase_sigma_yr=500.0,
        )
        assert pc.within_phase_sigma_yr == 500.0

    def test_default_sigma(self):
        from terrace_chrono.phase_chrono import PhaseChrono, _DEFAULT_SIGMA_INTRA
        from terrace_chrono.terrace_chrono import OSLSurface
        s = OSLSurface(14_000, 500, seed=1)
        pc = PhaseChrono(surfaces={"A": s}, elevation_ordering=[], n_phases=2)
        assert pc.within_phase_sigma_yr == _DEFAULT_SIGMA_INTRA


# ---------------------------------------------------------------------------
# PhaseChrono.constrain — basic correctness
# ---------------------------------------------------------------------------

class TestPhaseChronoRun:

    @pytest.fixture(scope="class")
    def two_surface_result(self):
        from terrace_chrono.phase_chrono import PhaseChrono
        from hidy_depth_profile.simulator import MonteCarloSimulator
        s_old = _make_settings(_CONC_OLD_A, _DEPTHS_A, n_solutions=300)
        s_yng = _make_settings(_CONC_YNG_A, _DEPTHS_A, n_solutions=300)
        r_old = MonteCarloSimulator(s_old).run(seed=1)
        r_yng = MonteCarloSimulator(s_yng).run(seed=2)
        pc = PhaseChrono(
            surfaces={"OLD": r_old, "YNG": r_yng},
            elevation_ordering=[("OLD", "YNG")],
            n_phases=2,
        )
        return pc.constrain(n_draws=500, seed=3)

    def test_n_accepted(self, two_surface_result):
        assert two_surface_result.n_accepted == 500

    def test_ages_shape(self, two_surface_result):
        for name in ("OLD", "YNG"):
            assert two_surface_result.ages[name].shape == (500,)

    def test_phase_ages_shape(self, two_surface_result):
        assert two_surface_result.phase_ages.shape == (500, 2)

    def test_phase_ages_ordered(self, two_surface_result):
        # phase 0 must always be >= phase 1 (phase 0 = oldest)
        assert np.all(
            two_surface_result.phase_ages[:, 0]
            >= two_surface_result.phase_ages[:, 1]
        )

    def test_assignment_probs_sum_to_one(self, two_surface_result):
        for name in ("OLD", "YNG"):
            total = two_surface_result.assignment_probs[name].sum()
            assert abs(total - 1.0) < 1e-10

    def test_n_phases_occupied_range(self, two_surface_result):
        occ = two_surface_result.n_phases_occupied
        assert np.all(occ >= 1)
        assert np.all(occ <= 2)

    def test_n_attempted_ge_n_accepted(self, two_surface_result):
        assert two_surface_result.n_attempted >= two_surface_result.n_accepted


# ---------------------------------------------------------------------------
# Phase assignment correctness
# ---------------------------------------------------------------------------

class TestPhaseAssignment:

    @pytest.fixture(scope="class")
    def four_surface_result(self):
        """Two old + two young surfaces; expect old→phase 0, young→phase 1."""
        from terrace_chrono.phase_chrono import PhaseChrono
        from hidy_depth_profile.simulator import MonteCarloSimulator
        r_o1 = MonteCarloSimulator(_make_settings(_CONC_OLD_A, _DEPTHS_A, 300)).run(seed=1)
        r_o2 = MonteCarloSimulator(_make_settings(_CONC_OLD_B, _DEPTHS_B, 300)).run(seed=2)
        r_y1 = MonteCarloSimulator(_make_settings(_CONC_YNG_A, _DEPTHS_A, 300)).run(seed=3)
        r_y2 = MonteCarloSimulator(_make_settings(_CONC_YNG_B, _DEPTHS_B, 300)).run(seed=4)
        pc = PhaseChrono(
            surfaces={"O1": r_o1, "O2": r_o2, "Y1": r_y1, "Y2": r_y2},
            elevation_ordering=[
                ("O1", "Y1"), ("O1", "Y2"),
                ("O2", "Y1"), ("O2", "Y2"),
            ],
            n_phases=2,
        )
        return pc.constrain(n_draws=500, seed=5)

    def test_old_surfaces_prefer_phase_0(self, four_surface_result):
        for name in ("O1", "O2"):
            assert four_surface_result.assignment_probs[name][0] > 0.7

    def test_young_surfaces_prefer_phase_1(self, four_surface_result):
        for name in ("Y1", "Y2"):
            assert four_surface_result.assignment_probs[name][1] > 0.7

    def test_old_phase_age_older_than_young(self, four_surface_result):
        mean_phase0 = four_surface_result.phase_ages[:, 0].mean()
        mean_phase1 = four_surface_result.phase_ages[:, 1].mean()
        assert mean_phase0 > mean_phase1


# ---------------------------------------------------------------------------
# Empty phase allowed
# ---------------------------------------------------------------------------

class TestEmptyPhase:

    def test_extra_phase_often_empty(self):
        """K=3 with only 2 clearly separated clusters → third phase mostly empty."""
        from terrace_chrono.phase_chrono import PhaseChrono
        from hidy_depth_profile.simulator import MonteCarloSimulator
        r_old = MonteCarloSimulator(_make_settings(_CONC_OLD_A, _DEPTHS_A, 200)).run(seed=1)
        r_yng = MonteCarloSimulator(_make_settings(_CONC_YNG_A, _DEPTHS_A, 200)).run(seed=2)
        pc = PhaseChrono(
            surfaces={"OLD": r_old, "YNG": r_yng},
            elevation_ordering=[("OLD", "YNG")],
            n_phases=3,
        )
        result = pc.constrain(n_draws=300, seed=6)
        # With only 2 surfaces, at most 2 phases can be occupied per draw
        assert np.all(result.n_phases_occupied <= 2)
        # And with well-separated clusters, both should usually be occupied
        assert np.mean(result.n_phases_occupied == 2) > 0.5


# ---------------------------------------------------------------------------
# OSLSurface compatibility
# ---------------------------------------------------------------------------

class TestOSLSurfaceInput:

    def test_osl_surface_as_input(self):
        from terrace_chrono.phase_chrono import PhaseChrono
        from terrace_chrono.terrace_chrono import OSLSurface
        from hidy_depth_profile.simulator import MonteCarloSimulator
        t_old = OSLSurface(mean_yr=19_000, sigma_yr=900, seed=1)
        r = MonteCarloSimulator(
            _make_settings(_CONC_OLD_A, _DEPTHS_A, 200)
        ).run(seed=2)
        # T2 sits above and predates T1 (T1 = lower, younger terrace)
        pc = PhaseChrono(
            surfaces={"T2": t_old, "T1": r},
            elevation_ordering=[("T2", "T1")],
            n_phases=2,
        )
        result = pc.constrain(n_draws=200, seed=3)
        assert result.n_accepted == 200
        assert result.phase_ages.shape == (200, 2)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

class TestReproducibility:

    def test_same_seed_same_output(self):
        from terrace_chrono.phase_chrono import PhaseChrono
        from terrace_chrono.terrace_chrono import OSLSurface
        make = lambda: PhaseChrono(
            surfaces={"T2": OSLSurface(14_000, 800, seed=0),
                      "T1": OSLSurface(10_000, 600, seed=0)},
            elevation_ordering=[("T2", "T1")],
            n_phases=2,
        ).constrain(n_draws=100, seed=7)
        r1 = make()
        r2 = make()
        np.testing.assert_array_equal(r1.phase_ages, r2.phase_ages)
        np.testing.assert_array_equal(r1.ages["T1"], r2.ages["T1"])


# ---------------------------------------------------------------------------
# select_n_phases
# ---------------------------------------------------------------------------

class TestSelectNPhases:
    """Two well-separated age clusters should favour K=2 over K=3."""

    @pytest.fixture(scope="class")
    def selection(self):
        from terrace_chrono import PhaseChrono
        from terrace_chrono.terrace_chrono import OSLSurface
        # Two old (~18 ka) and two young (~9 ka) surfaces: two clusters.
        # T-numbers increase with age (T1 = lowest, youngest terrace).
        surfaces = {
            "T4": OSLSurface(18_000, 400, seed=1),
            "T3": OSLSurface(17_800, 400, seed=2),
            "T2": OSLSurface(9_000, 400, seed=3),
            "T1": OSLSurface(8_800, 400, seed=4),
        }
        order = [("T4", "T2"), ("T3", "T2"), ("T2", "T1")]
        return PhaseChrono.select_n_phases(
            surfaces, order, k_range=range(1, 4),
            within_phase_sigma_yr=300, n_draws=4000, seed=5,
        )

    def test_one_row_per_k(self, selection):
        assert [r["n_phases"] for r in selection.per_k] == [1, 2, 3]

    def test_results_keyed_by_k(self, selection):
        assert set(selection.results.keys()) == {1, 2, 3}

    def test_full_occupancy_falls_with_excess_k(self, selection):
        frac = {r["n_phases"]: r["frac_fully_occupied"] for r in selection.per_k}
        # K=1 trivially fully occupied; K=3 should be much less so than K=2
        assert frac[1] == pytest.approx(1.0)
        assert frac[3] < frac[2]

    def test_suggested_k_is_two(self, selection):
        assert selection.suggested_k == 2

    def test_phase_ages_recorded(self, selection):
        for row in selection.per_k:
            assert len(row["phase_ages_ka"]) == row["n_phases"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def test_importable_from_top_level():
    from terrace_chrono import PhaseChrono, PhaseChronoResult, PhaseSelection
    assert PhaseChrono is not None
    assert PhaseChronoResult is not None
    assert PhaseSelection is not None
