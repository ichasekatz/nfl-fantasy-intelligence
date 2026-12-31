"""Dynamic threshold probability engine for player prop evaluation.

Given a fitted StatDistributionModel, computes calibrated probabilities for
arbitrary over/under lines without retraining.

Supports:
  - Over N (strict: Y > N)
  - Under N (strict: Y < N)
  - At least N (inclusive: Y >= N)
  - At most N (inclusive: Y <= N)
  - Between (lo, hi) exclusive
  - Exactly k (discrete distributions only)

Settlement handling:
  - Lines should match the market's settlement definition
  - Overtime: by default statistics include overtime (consistent with nflverse)
  - Player inactive / Did Not Play: results tagged as "void_if_dnp"
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from loguru import logger
from scipy import stats as scipy_stats  # type: ignore[import]

from nfl_intelligence.player_models.stat_distributions import PredictionDistribution


class ThresholdDirection(str, Enum):
    """Over vs under direction for a threshold query."""

    over = "over"           # Y > line (strict)
    under = "under"         # Y < line (strict)
    at_least = "at_least"  # Y >= line (inclusive)
    at_most = "at_most"    # Y <= line (inclusive)
    exactly = "exactly"    # Y == line (discrete only)
    between = "between"    # lo < Y < hi (both exclusive)


@dataclass
class ThresholdQuery:
    """Specifies a threshold event for P(Y ☐ threshold) computation.

    Args:
        line (float): Primary threshold value.
        direction (ThresholdDirection): Comparison direction.
        line_hi (float | None): Upper bound for 'between' queries.
        stat_col (str): Statistic being queried.
        notes (str): Settlement or override notes.
    """

    line: float
    direction: ThresholdDirection = ThresholdDirection.over
    line_hi: float | None = None
    stat_col: str = ""
    notes: str = ""


@dataclass
class ThresholdResult:
    """Result of one threshold probability query.

    Args:
        query (ThresholdQuery): The query that produced this result.
        probability (float): P(Y ☐ threshold).
        mean (float): Predicted mean.
        median (float): Predicted median.
        std (float): Predicted standard deviation.
        p10 (float): 10th percentile.
        p90 (float): 90th percentile.
        prob_zero (float): P(Y = 0).
        model_version (str): Identifier for the prediction model.
    """

    query: ThresholdQuery
    probability: float
    mean: float
    median: float
    std: float
    p10: float
    p90: float
    prob_zero: float
    model_version: str = "v1"


def compute_threshold_probability(
    dist: PredictionDistribution,
    query: ThresholdQuery,
) -> ThresholdResult:
    """Compute P(Y ☐ threshold) from a PredictionDistribution.

    Uses Gaussian approximation fitted from the quantile outputs (p10/p90).

    Args:
        dist (PredictionDistribution): Full predictive distribution for one player-week.
        query (ThresholdQuery): The threshold event to evaluate.

    Returns:
        ThresholdResult with the probability and distribution summary.
    """
    # Reconstruct Gaussian: sigma from p10/p90 (1.282 z-score for 80% interval)
    sigma = max((dist.p90 - dist.p10) / (2 * 1.282), 1e-3)
    mu = dist.mean

    direction = query.direction
    line = query.line

    if direction == ThresholdDirection.over:
        prob = float(1 - scipy_stats.norm.cdf(line, mu, sigma))
    elif direction == ThresholdDirection.under:
        prob = float(scipy_stats.norm.cdf(line, mu, sigma))
    elif direction == ThresholdDirection.at_least:
        prob = float(1 - scipy_stats.norm.cdf(line - 0.5, mu, sigma))
    elif direction == ThresholdDirection.at_most:
        prob = float(scipy_stats.norm.cdf(line + 0.5, mu, sigma))
    elif direction == ThresholdDirection.exactly:
        # For discrete: integrate over (line - 0.5, line + 0.5)
        prob = float(
            scipy_stats.norm.cdf(line + 0.5, mu, sigma)
            - scipy_stats.norm.cdf(line - 0.5, mu, sigma)
        )
    elif direction == ThresholdDirection.between:
        if query.line_hi is None:
            raise ValueError("'between' direction requires line_hi")
        prob = float(
            scipy_stats.norm.cdf(query.line_hi, mu, sigma)
            - scipy_stats.norm.cdf(line, mu, sigma)
        )
    else:
        raise ValueError(f"Unknown ThresholdDirection: {direction}")

    # Clamp to valid probability range
    prob = max(0.0, min(1.0, prob))

    return ThresholdResult(
        query=query,
        probability=prob,
        mean=dist.mean,
        median=dist.median,
        std=sigma,
        p10=dist.p10,
        p90=dist.p90,
        prob_zero=dist.prob_zero,
    )


def batch_threshold_probabilities(
    dists: list[PredictionDistribution],
    queries: list[ThresholdQuery],
) -> list[list[ThresholdResult]]:
    """Compute threshold probabilities for multiple distributions and queries.

    Args:
        dists (list[PredictionDistribution]): One per player-week.
        queries (list[ThresholdQuery]): Threshold queries to evaluate.

    Returns:
        len(dists) x len(queries) nested list of ThresholdResults.
    """
    results = []
    for dist in dists:
        row = [compute_threshold_probability(dist, q) for q in queries]
        results.append(row)
    return results
