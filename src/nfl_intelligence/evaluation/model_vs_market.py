"""Model vs Market accuracy comparison research module.

Answers: does the NFL prediction engine outperform market-implied forecasts?

Computes proper scoring rules (Brier, log-loss, CRPS) for both model
predictions and market-implied probabilities on the same resolved events.
Statistical differences are estimated with bootstrap confidence intervals.

All evaluations use only resolved events where:
  - Model probability was recorded before the event
  - Market quote was recorded before the event
  - Settlement outcome is known

No look-ahead bias. Market data must not be used as model training features.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ModelMarketRecord:
    """One resolved comparison between a model probability and a market quote.

    Args:
        event_id: Unique event identifier (e.g., game + player + stat + threshold).
        model_prob: Model's pre-event probability (0 to 1).
        market_prob: Market-implied probability pre-event (mid-price or best-bid).
        outcome: 1 if event resolved YES, 0 if resolved NO.
        stat_col: Stat column (e.g., "passing_yards").
        player_id: GSIS player identifier.
        season: NFL season.
        week: NFL week.
        threshold: Numeric threshold for this event.
        direction: "over" or "under".
        market_provider: Provider name (e.g., "kalshi", "polymarket").
    """

    event_id: str = ""
    model_prob: float = 0.5
    market_prob: float = 0.5
    outcome: int = 0  # 1 = YES, 0 = NO
    stat_col: str = ""
    player_id: str = ""
    season: int = 2023
    week: int = 1
    threshold: float = 0.0
    direction: str = "over"
    market_provider: str = ""


def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Mean squared error between probabilities and binary outcomes.

    Lower is better. Random model: 0.25. Perfect model: 0.0.

    Args:
        probs: Array of probabilities in [0, 1].
        outcomes: Array of binary outcomes (0 or 1).

    Returns:
        Brier score (mean squared error).
    """
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    outcomes = np.asarray(outcomes, dtype=float)
    return float(np.mean((probs - outcomes) ** 2))


def log_loss(probs: np.ndarray, outcomes: np.ndarray, eps: float = 1e-7) -> float:
    """Binary cross-entropy loss.

    Lower is better. Heavily penalizes confident wrong predictions.

    Args:
        probs: Array of probabilities in [0, 1].
        outcomes: Binary outcomes (0 or 1).
        eps: Clipping value to avoid log(0).

    Returns:
        Mean binary cross-entropy.
    """
    p = np.clip(np.asarray(probs, dtype=float), eps, 1 - eps)
    y = np.asarray(outcomes, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_skill_score(
    model_probs: np.ndarray,
    outcomes: np.ndarray,
    baseline_probs: np.ndarray | None = None,
) -> float:
    """Brier Skill Score comparing model to a baseline.

    BSS = 1 - BS_model / BS_baseline.
    Positive BSS means model beats baseline; 1.0 is perfect; 0.0 means no skill.

    Args:
        model_probs: Model probability estimates.
        outcomes: Binary outcomes.
        baseline_probs: Baseline probabilities. Defaults to market probabilities
            if provided; otherwise uses historical event-rate baseline.

    Returns:
        Brier Skill Score.
    """
    bs_model = brier_score(model_probs, outcomes)
    if baseline_probs is not None:
        bs_base = brier_score(np.asarray(baseline_probs, dtype=float), outcomes)
    else:
        mean_outcome = float(np.mean(outcomes))
        bs_base = float(mean_outcome * (1 - mean_outcome))
    if bs_base == 0:
        return float("nan")
    return float(1 - bs_model / bs_base)


@dataclass
class ComparisonReport:
    """Results of model vs market accuracy comparison.

    Args:
        n_events: Number of resolved events evaluated.
        model_brier: Model Brier score.
        market_brier: Market Brier score.
        model_logloss: Model log-loss.
        market_logloss: Market log-loss.
        brier_skill_score: BSS(model vs market). Positive = model better.
        model_brier_ci: (lower, upper) 95% bootstrap CI for model Brier.
        market_brier_ci: (lower, upper) 95% bootstrap CI for market Brier.
        difference_ci: (lower, upper) 95% CI for BS_market - BS_model.
        model_wins_fraction: Fraction of events where model Brier < market Brier.
        stat_col: Stat column filter (empty = all).
        market_provider: Provider filter (empty = all).
        seasons: Seasons evaluated.
    """

    n_events: int = 0
    model_brier: float = float("nan")
    market_brier: float = float("nan")
    model_logloss: float = float("nan")
    market_logloss: float = float("nan")
    brier_skill_score: float = float("nan")
    model_brier_ci: tuple[float, float] = (float("nan"), float("nan"))
    market_brier_ci: tuple[float, float] = (float("nan"), float("nan"))
    difference_ci: tuple[float, float] = (float("nan"), float("nan"))
    model_wins_fraction: float = float("nan")
    stat_col: str = ""
    market_provider: str = ""
    seasons: list[int] = field(default_factory=list)


def compare_model_vs_market(
    records: list[ModelMarketRecord],
    n_bootstrap: int = 1000,
    rng_seed: int = 42,
    stat_col: str = "",
    market_provider: str = "",
) -> ComparisonReport:
    """Compare model accuracy to market accuracy on resolved events.

    Args:
        records: List of resolved ModelMarketRecord comparisons.
        n_bootstrap: Bootstrap iterations for confidence intervals.
        rng_seed: Random seed for reproducibility.
        stat_col: Optional filter to one stat column.
        market_provider: Optional filter to one market provider.

    Returns:
        ComparisonReport with Brier scores, log-loss, skill score, and CIs.
    """
    filtered = records
    if stat_col:
        filtered = [r for r in filtered if r.stat_col == stat_col]
    if market_provider:
        filtered = [r for r in filtered if r.market_provider == market_provider]

    if len(filtered) < 2:
        return ComparisonReport(
            n_events=len(filtered),
            stat_col=stat_col,
            market_provider=market_provider,
        )

    model_p = np.array([r.model_prob for r in filtered])
    market_p = np.array([r.market_prob for r in filtered])
    outcomes = np.array([float(r.outcome) for r in filtered])
    seasons = sorted({r.season for r in filtered})

    bs_model = brier_score(model_p, outcomes)
    bs_market = brier_score(market_p, outcomes)
    ll_model = log_loss(model_p, outcomes)
    ll_market = log_loss(market_p, outcomes)
    bss = brier_skill_score(model_p, outcomes, baseline_probs=market_p)

    # Per-event: model Brier < market Brier
    per_event_model_bs = (model_p - outcomes) ** 2
    per_event_market_bs = (market_p - outcomes) ** 2
    model_wins = float(np.mean(per_event_model_bs < per_event_market_bs))

    # Bootstrap CIs
    rng = np.random.default_rng(rng_seed)
    n = len(filtered)
    model_bs_boot = np.zeros(n_bootstrap)
    market_bs_boot = np.zeros(n_bootstrap)
    diff_boot = np.zeros(n_bootstrap)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        model_bs_boot[i] = brier_score(model_p[idx], outcomes[idx])
        market_bs_boot[i] = brier_score(market_p[idx], outcomes[idx])
        diff_boot[i] = market_bs_boot[i] - model_bs_boot[i]

    model_ci = (float(np.percentile(model_bs_boot, 2.5)),
                float(np.percentile(model_bs_boot, 97.5)))
    market_ci = (float(np.percentile(market_bs_boot, 2.5)),
                 float(np.percentile(market_bs_boot, 97.5)))
    diff_ci = (float(np.percentile(diff_boot, 2.5)),
               float(np.percentile(diff_boot, 97.5)))

    return ComparisonReport(
        n_events=n,
        model_brier=bs_model,
        market_brier=bs_market,
        model_logloss=ll_model,
        market_logloss=ll_market,
        brier_skill_score=bss,
        model_brier_ci=model_ci,
        market_brier_ci=market_ci,
        difference_ci=diff_ci,
        model_wins_fraction=model_wins,
        stat_col=stat_col,
        market_provider=market_provider,
        seasons=seasons,
    )
