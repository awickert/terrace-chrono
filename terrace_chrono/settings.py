"""
Re-export hidy_depth_profile settings so users import only from terrace_chrono.
"""
from hidy_depth_profile.settings import _DistParam, ProfileSettings

__all__ = ["_DistParam", "ProfileSettings"]
