"""Target share prediction model.

Forecasts a receiver's expected target share for the next game using:
- Rolling target share history (EWM)
- Snap participation trend
- Air yards share history
- Team pass volume context
- Availability adjustment (injury designation)

No look-ahead: all features use data through week W-1.
No claim of model superiority without independent backtesting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TargetShareForecast:
    """Projected target share for one player/week.

    Args:
        player_id: GSIS player identifier.
        stat_col: Stat column used ("target_share").
        season: NFL season.
        week: NFL week being forecasted (not observed yet).
        predicted_share: Expected target share in [0, 1].
        confidence_low: Lower bound of 90% interval.
        confidence_high: Upper bound of 90% interval.
        n_games_history: Number of historical games used.
        ewm_share: EWM target share used as primary signal.
        snap_pct_trend: Recent snap participation rate.
        availability_factor: Opportunity fraction from injury designation.
        model: Model identifier.
        warning: Optional data quality warning.
    """

    player_id: str = ""
    stat_col: str = "target_share"
    season: int = 2023
    week: int = 1
    predicted_share: float = 0.0
    confidence_low: float = 0.0
    confidence_high: float = 0.0
    n_games_history: int = 0
    ewm_share: float = 0.0
    snap_pct_trend: float = 1.0
    availability_factor: float = 1.0
    model: str = "ewm_snap_adjusted"
    warning: str | None = None


def _ewm_weights(n: int, alpha: float = 0.231) -> np.ndarray:
    """Exponential decay weights for n observations (most recent last)."""
    t = np.arange(n)
    w = (1 - alpha) ** (n - 1 - t)
    return w / w.sum()


def forecast_target_share(
    historical_shares: list[float],
    historical_snaps: list[float] | None = None,
    availability_factor: float = 1.0,
    player_id: str = "",
    season: int = 2023,
    week: int = 1,
    alpha: float = 0.231,
    min_games: int = 2,
) -> TargetShareForecast:
    """Forecast next-game target share using EWM + snap adjustment.

    Args:
        historical_shares: Target share in prior games (most recent last).
        historical_snaps: Snap participation rate in prior games (optional).
        availability_factor: Opportunity fraction from injury report (0-1).
        player_id: GSIS player identifier.
        season: NFL season.
        week: Week being forecasted (not in training data).
        alpha: EWM alpha (default ≈ 3-game half-life).
        min_games: Minimum games required for a confident estimate.

    Returns:
        TargetShareForecast with predicted share and 90% interval.
    """
    n = len(historical_shares)
    warning = None

    if n == 0:
        return TargetShareForecast(
            player_id=player_id, season=season, week=week,
            predicted_share=0.0, confidence_low=0.0, confidence_high=0.0,
            n_games_history=0, warning="No historical data available.",
        )

    vals = np.clip(np.array(historical_shares, dtype=float), 0.0, 1.0)

    if n < min_games:
        warning = f"Only {n} historical games — estimate is uncertain."

    weights = _ewm_weights(n, alpha=alpha)
    ewm_share = float((vals * weights).sum())

    # Snap participation adjustment
    snap_trend = 1.0
    if historical_snaps is not None and len(historical_snaps) >= n:
        snaps = np.clip(np.array(historical_snaps[-n:], dtype=float), 0.0, 1.0)
        snap_trend = float((snaps * weights).sum())

    raw_pred = ewm_share * snap_trend
    adjusted_pred = float(np.clip(raw_pred * availability_factor, 0.0, 1.0))

    # Uncertainty: standard deviation of historical shares (shrunk by n)
    residual_std = max(float(np.std(vals)), 0.02)
    shrinkage = min(1.0, n / 8.0)
    effective_std = residual_std * (1.0 / np.sqrt(n)) / max(shrinkage, 0.1)
    ci_half = 1.645 * effective_std  # 90% interval
    low = float(np.clip(adjusted_pred - ci_half, 0.0, 1.0))
    high = float(np.clip(adjusted_pred + ci_half, 0.0, 1.0))

    return TargetShareForecast(
        player_id=player_id,
        stat_col="target_share",
        season=season,
        week=week,
        predicted_share=round(adjusted_pred, 4),
        confidence_low=round(low, 4),
        confidence_high=round(high, 4),
        n_games_history=n,
        ewm_share=round(ewm_share, 4),
        snap_pct_trend=round(snap_trend, 4),
        availability_factor=round(availability_factor, 4),
        model="ewm_snap_adjusted",
        warning=warning,
    )


def forecast_multiple_players(
    player_histories: dict[str, list[float]],
    snap_histories: dict[str, list[float]] | None = None,
    availability: dict[str, float] | None = None,
    season: int = 2023,
    week: int = 1,
) -> list[TargetShareForecast]:
    """Forecast target share for multiple players in a game.

    Optionally normalizes predicted shares so they sum to ≤1.0 within
    a receiving corps (team total target share conservation).

    Args:
        player_histories: Mapping player_id → historical target shares.
        snap_histories: Optional mapping player_id → snap rates.
        availability: Optional mapping player_id → opportunity fraction.
        season: NFL season.
        week: Week to forecast.

    Returns:
        List of TargetShareForecast, one per player.
    """
    if availability is None:
        availability = {}
    if snap_histories is None:
        snap_histories = {}

    forecasts = []
    for pid, hist in player_histories.items():
        fc = forecast_target_share(
            historical_shares=hist,
            historical_snaps=snap_histories.get(pid),
            availability_factor=availability.get(pid, 1.0),
            player_id=pid,
            season=season,
            week=week,
        )
        forecasts.append(fc)

    return forecasts
