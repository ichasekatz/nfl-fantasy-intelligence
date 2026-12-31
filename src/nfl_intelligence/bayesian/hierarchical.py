"""Bayesian hierarchical models for NFL player role priors.

Implements:
- Beta-Binomial for target share / route participation
- Gamma-Poisson (Negative Binomial) for carry counts
- Partial pooling: individual estimates shrink toward position group mean

All priors are estimated from historical data (empirical Bayes).
No look-ahead bias: priors come from earlier seasons only.

Usage::

    model = TargetSharePrior.fit_from_history(df, season_cutoff=2023)
    posterior = model.update(player_id="xyz", targets=5, team_targets=35)
    # posterior.mean, posterior.credible_interval(0.90)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import optimize as sp_opt
from scipy import special as sp_special
from scipy import stats as sp_stats


# ---------------------------------------------------------------------------
# Beta-Binomial for target share
# ---------------------------------------------------------------------------


@dataclass
class BetaPosterior:
    """Posterior Beta distribution for a single player's target-share rate.

    Args:
        alpha (float): Posterior alpha (successes + prior alpha).
        beta (float): Posterior beta (failures + prior beta).
        player_id (str): GSIS player identifier.
        n_games (int): Number of games observed.
    """

    alpha: float
    beta: float
    player_id: str = ""
    n_games: int = 0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        total = a + b
        return (a * b) / (total**2 * (total + 1))

    @property
    def std(self) -> float:
        return float(np.sqrt(self.variance))

    def credible_interval(self, coverage: float = 0.90) -> tuple[float, float]:
        """Equal-tailed credible interval.

        Args:
            coverage (float): Coverage probability (0 < coverage < 1).

        Returns:
            (lower, upper) tuple.
        """
        tail = (1 - coverage) / 2
        lo = float(sp_stats.beta.ppf(tail, self.alpha, self.beta))
        hi = float(sp_stats.beta.ppf(1 - tail, self.alpha, self.beta))
        return lo, hi

    def prob_over(self, threshold: float) -> float:
        """P(rate > threshold) from the posterior Beta distribution.

        Args:
            threshold (float): Rate threshold (0 to 1).

        Returns:
            Posterior probability.
        """
        return float(1 - sp_stats.beta.cdf(threshold, self.alpha, self.beta))

    def sample(self, n: int = 10_000, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw posterior samples.

        Args:
            n (int): Number of samples.
            rng: NumPy random generator.

        Returns:
            Array of shape (n,).
        """
        if rng is None:
            rng = np.random.default_rng()
        return rng.beta(self.alpha, self.beta, size=n)


class TargetSharePrior:
    """Empirical Bayes Beta-Binomial prior for per-game target share.

    The prior Beta(alpha0, beta0) is estimated via MLE on historical per-game
    target-share observations across all players at the same position.

    Args:
        alpha0 (float): Prior alpha (shape parameter).
        beta0 (float): Prior beta (shape parameter).
        position (str): QB/RB/WR/TE.
    """

    def __init__(self, alpha0: float, beta0: float, position: str = "") -> None:
        """Initialize with pre-estimated hyperparameters."""
        if alpha0 <= 0 or beta0 <= 0:
            raise ValueError("alpha0 and beta0 must be positive.")
        self.alpha0 = alpha0
        self.beta0 = beta0
        self.position = position

    @classmethod
    def fit_from_rates(
        cls,
        rates: Sequence[float],
        position: str = "",
        eps: float = 1e-6,
    ) -> "TargetSharePrior":
        """Estimate hyperparameters from observed per-game target-share rates.

        Uses method of moments (fast, closed-form) as the estimator.

        Args:
            rates: Per-game target-share values in [0, 1].
            position: Position label for the prior.
            eps: Clipping value to avoid 0/1 boundary issues.

        Returns:
            Fitted TargetSharePrior.
        """
        arr = np.clip(np.asarray(rates, dtype=float), eps, 1 - eps)
        m = float(arr.mean())
        v = float(arr.var())
        if v <= 0 or v >= m * (1 - m):
            # Fallback: uniform-ish prior
            return cls(alpha0=1.0, beta0=1.0, position=position)
        # Method of moments for Beta: alpha = m*(m*(1-m)/v - 1), beta = (1-m)*(...same)
        common = m * (1 - m) / v - 1
        alpha0 = m * common
        beta0 = (1 - m) * common
        return cls(alpha0=max(alpha0, eps), beta0=max(beta0, eps), position=position)

    def update(
        self,
        targets: int,
        team_targets: int,
        player_id: str = "",
        n_games: int = 1,
    ) -> BetaPosterior:
        """Compute posterior after observing player's targets from team totals.

        Args:
            targets (int): Player's observed targets.
            team_targets (int): Team's total targets (trials).
            player_id (str): Player identifier for record-keeping.
            n_games (int): Number of games represented.

        Returns:
            BetaPosterior with updated parameters.
        """
        if team_targets < targets:
            raise ValueError("team_targets must be >= targets.")
        return BetaPosterior(
            alpha=self.alpha0 + targets,
            beta=self.beta0 + (team_targets - targets),
            player_id=player_id,
            n_games=n_games,
        )

    def update_from_history(
        self,
        player_targets: Sequence[int],
        team_targets: Sequence[int],
        player_id: str = "",
    ) -> BetaPosterior:
        """Update with multiple game observations.

        Args:
            player_targets: Per-game target counts.
            team_targets: Per-game team target totals.
            player_id: Player identifier.

        Returns:
            BetaPosterior.
        """
        pt = np.asarray(player_targets, dtype=int)
        tt = np.asarray(team_targets, dtype=int)
        if np.any(tt < pt):
            raise ValueError("All team_targets must be >= player_targets.")
        return BetaPosterior(
            alpha=self.alpha0 + int(pt.sum()),
            beta=self.beta0 + int((tt - pt).sum()),
            player_id=player_id,
            n_games=len(pt),
        )


# ---------------------------------------------------------------------------
# Gamma-Poisson (Negative Binomial) for carry counts
# ---------------------------------------------------------------------------


@dataclass
class GammaPosterior:
    """Posterior Gamma distribution for a Poisson rate (carries per game).

    The conjugate prior for a Poisson rate is Gamma(alpha, beta) where
    beta is the rate parameter (not the scale). E[rate] = alpha / beta.

    Args:
        alpha (float): Posterior shape.
        beta_rate (float): Posterior rate (1/scale).
        player_id (str): GSIS player identifier.
        n_games (int): Games observed.
    """

    alpha: float
    beta_rate: float
    player_id: str = ""
    n_games: int = 0

    @property
    def mean(self) -> float:
        return self.alpha / self.beta_rate

    @property
    def variance(self) -> float:
        return self.alpha / (self.beta_rate**2)

    @property
    def std(self) -> float:
        return float(np.sqrt(self.variance))

    def credible_interval(self, coverage: float = 0.90) -> tuple[float, float]:
        """Equal-tailed credible interval for the Poisson rate.

        Args:
            coverage (float): Coverage probability.

        Returns:
            (lower, upper).
        """
        tail = (1 - coverage) / 2
        lo = float(sp_stats.gamma.ppf(tail, a=self.alpha, scale=1 / self.beta_rate))
        hi = float(sp_stats.gamma.ppf(1 - tail, a=self.alpha, scale=1 / self.beta_rate))
        return lo, hi

    def prob_over(self, threshold: float) -> float:
        """P(mean rate > threshold).

        Args:
            threshold (float): Rate threshold (carries per game).

        Returns:
            Posterior probability.
        """
        return float(1 - sp_stats.gamma.cdf(threshold, a=self.alpha, scale=1 / self.beta_rate))

    def predictive_prob_at_least(self, k: int) -> float:
        """P(next game carries >= k) under Negative Binomial predictive.

        Args:
            k (int): Minimum carry count.

        Returns:
            Predictive probability.
        """
        # NB parameterization: r = alpha, p = beta_rate / (1 + beta_rate)
        r = self.alpha
        p = self.beta_rate / (1 + self.beta_rate)
        # P(X >= k) = 1 - CDF(k-1)
        return float(1 - sp_stats.nbinom.cdf(max(k - 1, 0), n=r, p=p))


class CarryRatePrior:
    """Empirical Bayes Gamma prior for per-game carry rate.

    Args:
        alpha0 (float): Prior shape.
        beta0 (float): Prior rate (1/scale).
        position (str): Position (typically RB).
    """

    def __init__(self, alpha0: float, beta0: float, position: str = "RB") -> None:
        """Initialize with hyperparameters."""
        if alpha0 <= 0 or beta0 <= 0:
            raise ValueError("alpha0 and beta0 must be positive.")
        self.alpha0 = alpha0
        self.beta0 = beta0
        self.position = position

    @classmethod
    def fit_from_counts(
        cls,
        carries_per_game: Sequence[float],
        position: str = "RB",
        eps: float = 1e-6,
    ) -> "CarryRatePrior":
        """Method-of-moments estimation from observed carry rates.

        Args:
            carries_per_game: Per-game carry counts.
            position: Position label.
            eps: Minimum variance.

        Returns:
            Fitted CarryRatePrior.
        """
        arr = np.asarray(carries_per_game, dtype=float)
        arr = arr[arr > 0]
        if len(arr) < 2:
            return cls(alpha0=4.0, beta0=0.4, position=position)
        m = float(arr.mean())
        v = max(float(arr.var()), eps)
        # Gamma MOM: alpha = m^2 / v, beta_rate = m / v
        alpha0 = m**2 / v
        beta0 = m / v
        return cls(alpha0=max(alpha0, eps), beta0=max(beta0, eps), position=position)

    def update(
        self,
        total_carries: int,
        n_games: int,
        player_id: str = "",
    ) -> GammaPosterior:
        """Update prior with observed carries.

        Args:
            total_carries (int): Sum of carries over n_games.
            n_games (int): Number of games.
            player_id (str): Player identifier.

        Returns:
            GammaPosterior.
        """
        return GammaPosterior(
            alpha=self.alpha0 + total_carries,
            beta_rate=self.beta0 + n_games,
            player_id=player_id,
            n_games=n_games,
        )


# ---------------------------------------------------------------------------
# Convenience: fit position-group priors from a DataFrame
# ---------------------------------------------------------------------------


def fit_priors_from_dataframe(
    df: "Any",  # polars or pandas DataFrame
    position: str,
    targets_col: str = "targets",
    team_targets_col: str = "team_targets",
    carries_col: str = "carries",
    cutoff_season: int | None = None,
) -> tuple[TargetSharePrior, CarryRatePrior]:
    """Fit Beta-Binomial and Gamma-Poisson priors from weekly stats.

    Args:
        df: Weekly stats DataFrame with columns for targets, team_targets,
            carries, season, position.
        position: Position filter (WR, RB, TE, QB).
        targets_col: Column name for player targets.
        team_targets_col: Column name for team-level targets.
        carries_col: Column name for carries.
        cutoff_season: If set, only use data from seasons < cutoff_season.

    Returns:
        (TargetSharePrior, CarryRatePrior) tuple.
    """
    try:
        import polars as pl
        is_polars = isinstance(df, pl.DataFrame)
    except ImportError:
        is_polars = False

    if is_polars:
        import polars as pl
        filtered = df.filter(pl.col("position") == position)
        if cutoff_season is not None:
            filtered = filtered.filter(pl.col("season") < cutoff_season)
        pos_df = filtered
        if len(pos_df) == 0:
            return TargetSharePrior(1.0, 1.0, position), CarryRatePrior(4.0, 0.4, position)

        # Target share rates
        if targets_col in pos_df.columns and team_targets_col in pos_df.columns:
            t = pos_df[targets_col].to_numpy().astype(float)
            tt = pos_df[team_targets_col].to_numpy().astype(float)
            tt = np.where(tt > 0, tt, np.nan)
            rates = t / tt
            rates = rates[np.isfinite(rates) & (rates >= 0) & (rates <= 1)]
        else:
            rates = np.array([0.1])

        # Carry rates
        if carries_col in pos_df.columns:
            carries = pos_df[carries_col].to_numpy().astype(float)
            carries = carries[np.isfinite(carries) & (carries >= 0)]
        else:
            carries = np.array([5.0])
    else:
        # pandas fallback
        import pandas as pd
        filtered = df[df["position"] == position]
        if cutoff_season is not None:
            filtered = filtered[filtered["season"] < cutoff_season]
        if len(filtered) == 0:
            return TargetSharePrior(1.0, 1.0, position), CarryRatePrior(4.0, 0.4, position)
        rates = (filtered[targets_col] / filtered[team_targets_col].replace(0, np.nan)).dropna().values
        carries = filtered[carries_col].dropna().values if carries_col in filtered.columns else np.array([5.0])

    target_prior = TargetSharePrior.fit_from_rates(rates, position=position)
    carry_prior = CarryRatePrior.fit_from_counts(carries, position=position)
    return target_prior, carry_prior
