"""Bayesian hierarchical models for NFL player role priors.

Provides Beta-Binomial (target share) and Gamma-Poisson (carry rate)
conjugate models with empirical Bayes hyperparameter estimation.
"""

from nfl_intelligence.bayesian.hierarchical import (
    BetaPosterior,
    CarryRatePrior,
    GammaPosterior,
    TargetSharePrior,
    fit_priors_from_dataframe,
)

__all__ = [
    "BetaPosterior",
    "CarryRatePrior",
    "GammaPosterior",
    "TargetSharePrior",
    "fit_priors_from_dataframe",
]
