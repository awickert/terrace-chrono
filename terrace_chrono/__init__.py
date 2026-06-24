"""
terrace_chrono
==============
Terrace chronology: joint inversion of surface ages from multiple
geochronological methods with stratigraphic ordering and latent-phase
clustering.

Users import only this package.  Underlying chronometer libraries
(hidy-depth-profile for ¹⁰Be depth profiles, and future packages for
other methods) are managed as dependencies and re-exported here.

Example
-------
::

    from terrace_chrono import (
        ProfileSettings, MonteCarloSimulator, JointSimulator,
        TerraceChrono, OSLSurface, PhaseChrono,
    )
    from terrace_chrono.settings import _DistParam
"""

# ¹⁰Be depth-profile simulator (hidy-depth-profile)
from hidy_depth_profile import (
    ProfileSettings,
    MonteCarloSimulator,
    JointSimulator,
    JointResults,
)

# Terrace ordering and phase-clustering tools
from .terrace_chrono import TerraceChrono, TerraChronoResult, OSLSurface
from .phase_chrono import PhaseChrono, PhaseChronoResult

__version__ = "0.1.0"
__all__ = [
    # ¹⁰Be
    "ProfileSettings",
    "MonteCarloSimulator",
    "JointSimulator",
    "JointResults",
    # Terrace tools
    "TerraceChrono",
    "TerraChronoResult",
    "OSLSurface",
    "PhaseChrono",
    "PhaseChronoResult",
]
