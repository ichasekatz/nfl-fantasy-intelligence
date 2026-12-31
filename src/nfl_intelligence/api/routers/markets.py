"""Markets router — read-only market data and discrepancy endpoints.

Endpoints:
  GET /markets/providers   — list configured market providers
  GET /markets/contracts   — available NFL market contracts
  GET /markets/discrepancy — model vs market probability gaps

All endpoints are read-only. No order placement. No real-money trading.
Market data is for research purposes only. Kalshi/Polymarket API keys
are optional — without them, endpoints return mock status.

IMPORTANT: Market data must not be used as model training features
without verifying each provider's current API terms of service.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel

router = APIRouter(prefix="/markets", tags=["markets"])


class ProviderStatus(BaseModel):
    provider: str
    configured: bool
    description: str
    terms_url: str
    training_allowed: bool


class ContractRow(BaseModel):
    contract_id: str
    provider: str
    title: str
    player_name: str
    stat_col: str
    threshold: float | None
    direction: str
    status: str
    yes_bid: float | None
    yes_ask: float | None
    implied_prob: float | None
    volume_usd: float | None
    retrieved_at: str
    research_disclaimer: str


class DiscrepancyRow(BaseModel):
    contract_id: str
    provider: str
    player_name: str
    stat_col: str
    threshold: float | None
    direction: str
    model_prob: float | None
    market_implied_prob: float | None
    raw_gap: float | None
    fee_adjusted_gap: float | None
    model_std: float | None
    confidence: str
    warning: str


@router.get("/providers", response_model=list[ProviderStatus])
async def get_providers() -> list[ProviderStatus]:
    """Return status of all configured market data providers.

    Returns:
        List of provider configuration status.
    """
    kalshi_key = os.environ.get("KALSHI_API_KEY", "")
    poly_key = os.environ.get("POLYMARKET_API_KEY", "")

    return [
        ProviderStatus(
            provider="kalshi",
            configured=bool(kalshi_key),
            description="CFTC-regulated prediction market exchange. "
                        "Contracts settle at $1.00 for YES outcome. "
                        "~7% fee on profit.",
            terms_url="https://kalshi.com/terms-of-service",
            training_allowed=False,
        ),
        ProviderStatus(
            provider="polymarket",
            configured=bool(poly_key),
            description="Decentralized prediction market on Polygon. "
                        "USDC-denominated. Settlement via UMA oracle.",
            terms_url="https://polymarket.com/tos",
            training_allowed=False,
        ),
    ]


@router.get("/contracts", response_model=list[ContractRow])
async def get_contracts(
    provider: Annotated[str | None, Query(description="Filter by provider")] = None,
    status: Annotated[str, Query(description="open/closed/all")] = "open",
) -> list[ContractRow]:
    """Fetch available NFL market contracts.

    Requires KALSHI_API_KEY or POLYMARKET_API_KEY env vars.
    Returns empty list if no API keys configured.

    Args:
        provider: Optional filter ('kalshi' or 'polymarket').
        status: Filter by market status.
    """
    contracts: list[ContractRow] = []
    disclaimer = (
        "Research use only. Not investment advice. "
        "Verify settlement rules before comparing to model probabilities."
    )
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    kalshi_key = os.environ.get("KALSHI_API_KEY", "")
    if kalshi_key and provider in (None, "kalshi"):
        try:
            from nfl_intelligence.markets.kalshi import KalshiConnector
            conn = KalshiConnector(api_key=kalshi_key)
            raw_contracts = conn.fetch_nfl_contracts(status=status, limit=50)
            quotes_map = {c.contract_id: conn.fetch_quote(c.contract_id) for c in raw_contracts[:20]}
            for c in raw_contracts:
                q = quotes_map.get(c.contract_id)
                yes_bid = q.yes_bid if q else None
                yes_ask = q.yes_ask if q else None
                # Implied prob from ask (executable for buyer)
                implied = round(yes_ask, 4) if yes_ask is not None else None
                contracts.append(
                    ContractRow(
                        contract_id=c.contract_id,
                        provider="kalshi",
                        title=c.title,
                        player_name=c.player_name_raw,
                        stat_col=c.stat_col_raw,
                        threshold=c.threshold_raw,
                        direction=c.direction_raw,
                        status=c.status,
                        yes_bid=yes_bid,
                        yes_ask=yes_ask,
                        implied_prob=implied,
                        volume_usd=c.volume_usd,
                        retrieved_at=now_str,
                        research_disclaimer=disclaimer,
                    )
                )
        except Exception:
            pass  # API unavailable — return empty

    return contracts


@router.get("/discrepancy", response_model=list[DiscrepancyRow])
async def get_discrepancy(
    min_gap: Annotated[float, Query(description="Minimum absolute probability gap to include")] = 0.05,
) -> list[DiscrepancyRow]:
    """Compare model probabilities against market-implied probabilities.

    Returns contracts where model and market differ by >= min_gap.

    Important: A positive gap does not imply profitable trading opportunity.
    Fee structures, execution costs, and model uncertainty must be considered.

    Args:
        min_gap: Minimum |model_prob - market_prob| to include in results.
    """
    import polars as pl
    from nfl_intelligence.markets.discrepancy import compute_discrepancy

    cache_path = processed_dir / "market_discrepancies.parquet"
    if not cache_path.exists():
        # Return empty with explanation
        return []

    df = pl.read_parquet(str(cache_path))
    rows: list[DiscrepancyRow] = []
    for row in df.to_dicts():
        gap = row.get("raw_gap")
        if gap is None or abs(gap) < min_gap:
            continue
        rows.append(
            DiscrepancyRow(
                contract_id=str(row.get("contract_id", "")),
                provider=str(row.get("provider", "")),
                player_name=str(row.get("player_name", "")),
                stat_col=str(row.get("stat_col", "")),
                threshold=row.get("threshold"),
                direction=str(row.get("direction", "over")),
                model_prob=row.get("model_prob"),
                market_implied_prob=row.get("market_implied_prob"),
                raw_gap=row.get("raw_gap"),
                fee_adjusted_gap=row.get("fee_adjusted_gap"),
                model_std=row.get("model_std"),
                confidence=str(row.get("confidence", "unknown")),
                warning=(
                    "Model gap does not guarantee profitable execution. "
                    "Verify fees, settlement rules, and model calibration."
                ),
            )
        )
    return rows


class AccuracyRow(BaseModel):
    player_id: str
    stat_col: str
    threshold: float
    n_events: int
    model_brier: float
    model_log_loss: float
    model_avg_prob: float
    market_brier: float | None
    market_log_loss: float | None
    market_avg_price: float | None
    model_better: bool | None
    brier_diff: float | None
    note: str


class AccuracyAggregation(BaseModel):
    n_rows: int
    avg_model_brier: float
    median_model_brier: float
    best_model_brier: float
    worst_model_brier: float
    n_with_market: int | None
    avg_market_brier: float | None
    model_win_rate: float | None
    avg_brier_diff: float | None
    note: str | None


class AccuracyComparisonResponse(BaseModel):
    rows: list[AccuracyRow]
    aggregate: AccuracyAggregation
    disclaimer: str


@router.get("/accuracy", response_model=AccuracyComparisonResponse)
async def get_accuracy_comparison(
    position: Annotated[str, Query()] = "WR",
    stat_col: Annotated[str, Query()] = "receiving_yards",
    threshold: Annotated[float, Query()] = 74.5,
    min_events: Annotated[int, Query(ge=1, le=100)] = 10,
) -> AccuracyComparisonResponse:
    """Compare model vs market Brier scores on a threshold event.

    Uses walk-forward predictions (no look-ahead). Market prices from cached
    discrepancy parquet if available, otherwise model-only comparison.

    Args:
        position: Player position.
        stat_col: Stat column.
        threshold: Over/under line.
        min_events: Min games per player.
    """
    import polars as pl
    from nfl_intelligence.markets.accuracy_comparison import (
        AccuracyRow as _ARow,
        aggregate_accuracy_comparison,
        compare_model_vs_market,
    )

    disclaimer = (
        "Brier score comparison is research-only. "
        "Statistical accuracy vs market does not guarantee profitable execution. "
        "Market prices are from cached research data, not live executable quotes."
    )

    pred_path = processed_dir / f"wf_preds_{position.lower()}.parquet"
    if not pred_path.exists():
        return AccuracyComparisonResponse(
            rows=[],
            aggregate=AccuracyAggregation(
                n_rows=0, avg_model_brier=0, median_model_brier=0,
                best_model_brier=0, worst_model_brier=0,
                n_with_market=None, avg_market_brier=None,
                model_win_rate=None, avg_brier_diff=None, note="No predictions found.",
            ),
            disclaimer=disclaimer,
        )

    df = pl.read_parquet(str(pred_path))
    std_col = f"pred_{stat_col}_std"
    has_std = std_col in df.columns

    raw_rows = compare_model_vs_market(
        df,
        stat_col=stat_col,
        threshold=threshold,
        std_col=std_col if has_std else None,
        min_events=min_events,
    )
    agg = aggregate_accuracy_comparison(raw_rows)

    rows = [
        AccuracyRow(
            player_id=r.player_id,
            stat_col=r.stat_col,
            threshold=r.threshold,
            n_events=r.n_events,
            model_brier=r.model_brier,
            model_log_loss=r.model_log_loss,
            model_avg_prob=r.model_avg_prob,
            market_brier=r.market_brier,
            market_log_loss=r.market_log_loss,
            market_avg_price=r.market_avg_price,
            model_better=r.model_better,
            brier_diff=r.brier_diff,
            note=r.note,
        )
        for r in raw_rows
    ]

    return AccuracyComparisonResponse(
        rows=rows,
        aggregate=AccuracyAggregation(
            n_rows=agg.get("n_rows", 0),
            avg_model_brier=agg.get("avg_model_brier", 0.0),
            median_model_brier=agg.get("median_model_brier", 0.0),
            best_model_brier=agg.get("best_model_brier", 0.0),
            worst_model_brier=agg.get("worst_model_brier", 0.0),
            n_with_market=agg.get("n_with_market"),
            avg_market_brier=agg.get("avg_market_brier"),
            model_win_rate=agg.get("model_win_rate"),
            avg_brier_diff=agg.get("avg_brier_diff"),
            note=agg.get("note"),
        ),
        disclaimer=disclaimer,
    )


class SnapshotRow(BaseModel):
    player_id: str
    stat_col: str
    season: int
    week: int
    snapshot_at: str
    predicted_mean: float
    predicted_std: float | None
    threshold: float | None
    prob_over: float | None
    actual: float | None


@router.get("/snapshots", response_model=list[SnapshotRow])
async def get_prediction_snapshots(
    player_id: Annotated[str | None, Query()] = None,
    stat_col: Annotated[str | None, Query()] = None,
    season: Annotated[int | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[SnapshotRow]:
    """Return stored prediction snapshots (forecast history over time).

    Args:
        player_id: Optional player filter.
        stat_col: Optional stat filter.
        season: Optional season filter.
        limit: Max rows to return.
    """
    from nfl_intelligence.markets.prediction_tracker import load_snapshots

    rows = load_snapshots(
        processed_dir / "prediction_snapshots.parquet",
        player_id=player_id,
        stat_col=stat_col,
        season=season,
    )
    return [
        SnapshotRow(
            player_id=str(r.get("player_id", "")),
            stat_col=str(r.get("stat_col", "")),
            season=int(r.get("season", 0) or 0),
            week=int(r.get("week", 0) or 0),
            snapshot_at=str(r.get("snapshot_at", "")),
            predicted_mean=float(r.get("predicted_mean", 0) or 0),
            predicted_std=r.get("predicted_std"),
            threshold=r.get("threshold"),
            prob_over=r.get("prob_over"),
            actual=r.get("actual"),
        )
        for r in rows[:limit]
    ]


class BrierComparisonReport(BaseModel):
    n_events: int
    model_brier: float | None
    market_brier: float | None
    model_logloss: float | None
    market_logloss: float | None
    brier_skill_score: float | None
    model_brier_ci_lo: float | None
    model_brier_ci_hi: float | None
    market_brier_ci_lo: float | None
    market_brier_ci_hi: float | None
    difference_ci_lo: float | None
    difference_ci_hi: float | None
    model_wins_fraction: float | None
    stat_col: str
    market_provider: str
    seasons: list[int]
    disclaimer: str


@router.get("/brier-comparison", response_model=BrierComparisonReport)
async def get_brier_comparison(
    stat_col: Annotated[str, Query()] = "",
    market_provider: Annotated[str, Query()] = "",
    n_bootstrap: Annotated[int, Query(ge=100, le=5000)] = 1000,
) -> BrierComparisonReport:
    """Proper scoring rule comparison (Brier score + 95% bootstrap CI) of model vs market.

    Uses resolved ModelMarketRecord events from prediction_snapshots. If no
    matched events exist, returns empty report (n_events=0).

    Args:
        stat_col: Optional filter by stat column.
        market_provider: Optional filter by market provider name.
        n_bootstrap: Bootstrap iterations for confidence intervals.
    """
    import math
    from nfl_intelligence.evaluation.model_vs_market import (
        ModelMarketRecord,
        compare_model_vs_market,
    )
    from nfl_intelligence.markets.prediction_tracker import load_snapshots

    disclaimer = (
        "Brier score comparison is research-only. "
        "Statistical accuracy vs market does not guarantee profitable execution. "
        "Market prices from cached research data, not live executable quotes."
    )

    try:
        rows = load_snapshots(
            processed_dir / "prediction_snapshots.parquet",
            stat_col=stat_col if stat_col else None,
        )
    except Exception:
        rows = []
    records: list[ModelMarketRecord] = []
    for r in rows:
        try:
            if r.get("prob_over") is None or r.get("actual") is None:
                continue
            if r.get("market_mid") is None:
                continue
            r_provider = str(r.get("market_provider", ""))
            if market_provider and r_provider != market_provider:
                continue
            threshold = float(r.get("threshold") or 0.0)
            actual_val = float(r.get("actual") or 0.0)
            outcome = 1 if actual_val > threshold else 0
            records.append(ModelMarketRecord(
                event_id=f"{r.get('player_id')}_{r.get('stat_col')}_{r.get('season')}_{r.get('week')}_{threshold}",
                model_prob=float(r.get("prob_over", 0.5)),
                market_prob=float(r.get("market_mid", 0.5)),
                outcome=outcome,
                stat_col=str(r.get("stat_col", "")),
                player_id=str(r.get("player_id", "")),
                season=int(r.get("season", 0) or 0),
                week=int(r.get("week", 0) or 0),
                threshold=threshold,
                direction="over",
                market_provider=r_provider,
            ))
        except (TypeError, ValueError):
            continue

    report = compare_model_vs_market(
        records,
        n_bootstrap=n_bootstrap,
        stat_col=stat_col,
        market_provider=market_provider,
    )

    def _nan_to_none(v: float) -> float | None:
        return None if math.isnan(v) else round(v, 5)

    return BrierComparisonReport(
        n_events=report.n_events,
        model_brier=_nan_to_none(report.model_brier),
        market_brier=_nan_to_none(report.market_brier),
        model_logloss=_nan_to_none(report.model_logloss),
        market_logloss=_nan_to_none(report.market_logloss),
        brier_skill_score=_nan_to_none(report.brier_skill_score),
        model_brier_ci_lo=_nan_to_none(report.model_brier_ci[0]),
        model_brier_ci_hi=_nan_to_none(report.model_brier_ci[1]),
        market_brier_ci_lo=_nan_to_none(report.market_brier_ci[0]),
        market_brier_ci_hi=_nan_to_none(report.market_brier_ci[1]),
        difference_ci_lo=_nan_to_none(report.difference_ci[0]),
        difference_ci_hi=_nan_to_none(report.difference_ci[1]),
        model_wins_fraction=_nan_to_none(report.model_wins_fraction),
        stat_col=stat_col,
        market_provider=market_provider,
        seasons=report.seasons,
        disclaimer=disclaimer,
    )
