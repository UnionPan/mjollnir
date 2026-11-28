"""
Neural Posterior Estimation (NPE) infrastructure for Heston calibration.

Provides:
- Prior distributions and parameter transforms
- JAX-based Heston simulator
- Summary feature extraction for NPE training
"""
from .simulate import (
    PRIOR_LOW,
    PRIOR_HIGH,
    FEATURE_NAMES,
    in_prior_support,
    sample_prior,
    simulate_heston_paths,
    summary_features,
    to_unconstrained,
    to_natural,
)

__all__ = [
    "FEATURE_NAMES",
    "PRIOR_HIGH",
    "PRIOR_LOW",
    "in_prior_support",
    "sample_prior",
    "simulate_heston_paths",
    "summary_features",
    "to_natural",
    "to_unconstrained",
]
