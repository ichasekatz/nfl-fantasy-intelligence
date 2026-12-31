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
from datetime import datetime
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
    now_str = datetime.utcnow().isoformat() + "Z"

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
