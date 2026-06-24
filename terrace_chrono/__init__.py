"""
terrace_chrono
==============
Terrace chronology tools: joint ordering and latent-phase clustering
of surface age posteriors from any geochronological method.

Works with any object whose ``.age`` attribute returns an array of age
samples in years — including MonteCarloSimulator results, JointSimulator
results, and OSLSurface objects from the hidy-depth-profile package.
"""

from .terrace_chrono import TerraceChrono, TerraChronoResult, OSLSurface
from .phase_chrono import PhaseChrono, PhaseChronoResult

__version__ = "0.1.0"
__all__ = [
    "TerraceChrono",
    "TerraChronoResult",
    "OSLSurface",
    "PhaseChrono",
    "PhaseChronoResult",
]
