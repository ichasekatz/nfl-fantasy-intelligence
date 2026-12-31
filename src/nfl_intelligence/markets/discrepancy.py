"""Market-pricing discrepancy engine.

Compares model probability estimates with executable market prices to identify
theoretically favorable positions. All computations use bid/ask prices (not midpoints).

IMPORTANT CAVEATS:
  - A positive theoretical edge does NOT guarantee profit.
  - Market prices are efficient and may reflect information the model lacks.
  - Fee-adjusted EV calculations require verified fee rates per market.
  - Liquidity constraints, slippage, and fill probability affect realized returns.
  - Model uncertainty should widen the confidence interval around the edge.
  - Only use for research / paper trading — no automated real-money trading.

Methodology:
  For buying YES:
    P_model = model's estimated probability of YES outcome
    cost = YES ask price (what you pay per contract)
    payout = $1.00 per contract (Kalshi) or $1.00 USDC (Polymarket)
    gross_ev = P_model * payout - cost
    net_ev = gross_ev - fee_rate * payout * P_model  (approximate)
    edge = P_model - cost / (1 - fee_rate)   = model vs break-even probability

  Positive net_ev suggests the market may be mis-priced relative to the model,
  ASSUMING the model is well-calibrated for this player-stat-matchup combination.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as _dt
from datetime import datetime

from loguru import logger

from nfl_intelligence.markets.base import MarketQuote
from nfl_intelligence.markets.matching import MatchedContract


@dataclass
class DiscrepancyResult:
    """Theoretical edge calculation for one contract.

    Args:
        matched (MatchedContract): The matched market contract.
        model_prob (float): Model's estimated probability of YES outcome.
        model_std (float): Model's uncertainty (std of probability estimate).
        yes_ask (float): Executable YES ask price.
        fee_rate (float): Platform fee fraction.
        gross_ev (float): Gross expected value per contract.
        net_ev (float): Net expected value after fees.
        edge (float): P_model - breakeven_prob (> 0 = model favors YES).
        conservative_edge (float): edge - 1.96 * model_std (95% lower bound).
        liquidity (float | None): Order book depth in USD.
        quote_age_seconds (float): Seconds since quote was retrieved.
        is_research_signal (bool): True if net_ev > 0 and conservative_edge > 0.
    """

    matched: MatchedContract
    model_prob: float
    model_std: float
    yes_ask: float
    fee_rate: float
    gross_ev: float
    net_ev: float
    edge: float
    conservative_edge: float
    liquidity: float | None
    quote_age_seconds: float
    is_research_signal: bool


def compute_discrepancy(
    matched: MatchedContract,
    model_prob: float,
    model_std: float,
    quote: MarketQuote,
    direction: str = "yes",
) -> DiscrepancyResult:
    """Compute fee-adjusted theoretical edge for one contract.

    Args:
        matched (MatchedContract): Matched market contract.
        model_prob (float): Model's estimated probability of YES outcome.
        model_std (float): Standard deviation of the model's probability estimate.
        quote (MarketQuote): Current bid/ask prices.
        direction (str): "yes" to evaluate buying YES, "no" to evaluate buying NO.

    Returns:
        DiscrepancyResult with full edge calculation.
    """
    fee = quote.fee_rate

    if direction == "yes":
        cost = quote.yes_ask
        # Break-even probability: cost of buying YES must be justified by P(YES)
        breakeven = cost / max(1 - fee, 0.01)
        gross_ev = model_prob - cost
        # Approximate net EV: gross minus fees on expected payout
        net_ev = gross_ev - fee * model_prob
        edge = model_prob - breakeven
    else:
        # Buying NO (shorting YES): payout if outcome is NO
        cost = quote.no_ask
        p_no = 1.0 - model_prob
        std_no = model_std  # same magnitude
        breakeven = cost / max(1 - fee, 0.01)
        gross_ev = p_no - cost
        net_ev = gross_ev - fee * p_no
        edge = p_no - breakeven
        model_prob = p_no
        model_std = std_no

    conservative_edge = edge - 1.96 * model_std
    is_signal = net_ev > 0 and conservative_edge > 0

    quote_age = (_dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None) - quote.retrieved_at).total_seconds()

    return DiscrepancyResult(
        matched=matched,
        model_prob=model_prob,
        model_std=model_std,
        yes_ask=cost,
        fee_rate=fee,
        gross_ev=gross_ev,
        net_ev=net_ev,
        edge=edge,
        conservative_edge=conservative_edge,
        liquidity=quote.liquidity,
        quote_age_seconds=quote_age,
        is_research_signal=is_signal,
    )


def rank_discrepancies(
    results: list[DiscrepancyResult],
    min_confidence: float = 0.6,
    max_quote_age_seconds: float = 300.0,
) -> list[DiscrepancyResult]:
    """Filter and rank discrepancy results by net EV.

    Args:
        results (list[DiscrepancyResult]): All computed discrepancies.
        min_confidence (float): Minimum match confidence to include.
        max_quote_age_seconds (float): Stale quote threshold.

    Returns:
        Filtered list sorted by net_ev descending.
    """
    filtered = [
        r for r in results
        if r.matched.confidence >= min_confidence
        and r.quote_age_seconds <= max_quote_age_seconds
    ]
    ranked = sorted(filtered, key=lambda r: r.net_ev, reverse=True)
    n_signals = sum(1 for r in ranked if r.is_research_signal)
    logger.info(
        "Discrepancy engine: {} results after filter, {} research signals",
        len(ranked), n_signals,
    )
    return ranked
