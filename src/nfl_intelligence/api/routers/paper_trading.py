"""Paper trading router — research simulation of market predictions.

Endpoints:
  GET  /paper-trading/summary  — bankroll and performance summary
  GET  /paper-trading/bets     — bet log
  POST /paper-trading/simulate — run hypothetical simulation

All results are simulations only. No real money. No real orders.
Past simulated results do not predict future market performance.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel

from nfl_intelligence.api.paths import processed_dir

router = APIRouter(prefix="/paper-trading", tags=["paper-trading"])


class BetRow(BaseModel):
    contract_id: str
    player_name: str
    stat_col: str
    threshold: float
    direction: str
    model_prob: float
    market_price: float
    stake: float
    edge: float
    outcome: bool | None
    pnl: float | None
    placed_at: str


class PaperTradingSimRequest(BaseModel):
    bankroll: float = 1000.0
    min_edge: float = 0.08
    kelly_fraction: float = 0.25
    fee_rate: float = 0.07
    n_bets: int = 50
    seed: int = 42


class PaperTradingSimResult(BaseModel):
    final_bankroll: float
    total_bets: int
    wins: int
    losses: int
    win_rate: float
    total_pnl: float
    roi: float
    max_drawdown: float
    bets: list[BetRow]
    disclaimer: str


class PaperTradingSummary(BaseModel):
    total_bets: int
    pending_bets: int
    settled_bets: int
    wins: int
    win_rate: float
    total_pnl: float
    bankroll: float
    max_drawdown: float
    disclaimer: str


@router.get("/summary", response_model=PaperTradingSummary)
async def get_paper_trading_summary() -> PaperTradingSummary:
    """Return paper trading performance summary from stored bet log.

    Returns empty summary if no bets recorded yet.
    """
    import polars as pl

    disclaimer = (
        "Simulation only. No real money. Historical market prices may not "
        "reflect actual executable prices. Results do not predict future performance."
    )

    bet_log = processed_dir / "paper_bets.parquet"
    if not bet_log.exists():
        return PaperTradingSummary(
            total_bets=0, pending_bets=0, settled_bets=0,
            wins=0, win_rate=0.0, total_pnl=0.0,
            bankroll=1000.0, max_drawdown=0.0,
            disclaimer=disclaimer,
        )

    df = pl.read_parquet(str(bet_log))
    total = len(df)
    pending = int(df["outcome"].is_null().sum()) if "outcome" in df.columns else 0
    settled = total - pending

    pnl_col = "pnl" if "pnl" in df.columns else None
    outcome_col = "outcome" if "outcome" in df.columns else None
    wins = int((df[outcome_col] == True).sum()) if outcome_col else 0  # noqa: E712
    win_rate = wins / max(settled, 1)
    total_pnl = float(df[pnl_col].drop_nulls().sum()) if pnl_col else 0.0
    bankroll_col = "running_bankroll" if "running_bankroll" in df.columns else None
    bankroll = float(df[bankroll_col][-1]) if bankroll_col else 1000.0 + total_pnl

    # Max drawdown from running bankroll
    if bankroll_col:
        bk = df[bankroll_col].to_numpy()
        peak = bk.cummax() if hasattr(bk, "cummax") else bk
        import numpy as _np
        peak = _np.maximum.accumulate(bk)
        drawdown = (peak - bk) / (peak + 1e-9)
        max_dd = float(drawdown.max())
    else:
        max_dd = 0.0

    return PaperTradingSummary(
        total_bets=total, pending_bets=pending, settled_bets=settled,
        wins=wins, win_rate=round(win_rate, 4), total_pnl=round(total_pnl, 2),
        bankroll=round(bankroll, 2), max_drawdown=round(max_dd, 4),
        disclaimer=disclaimer,
    )


@router.post("/simulate", response_model=PaperTradingSimResult)
async def run_simulation(req: PaperTradingSimRequest) -> PaperTradingSimResult:
    """Run a hypothetical paper trading simulation using synthetic signals.

    Uses random model/market price pairs to demonstrate the simulator mechanics.
    For realistic results, connect to actual market data via Kalshi/Polymarket API.

    Args:
        req: Simulation parameters.
    """
    import numpy as np

    rng = np.random.default_rng(req.seed)
    bankroll = req.bankroll
    bets: list[BetRow] = []
    pnl_series: list[float] = []
    n_wins = 0

    disclaimer = (
        "SIMULATION ONLY — synthetic signals, random outcomes. "
        "No real market data. No real money. "
        "This demonstrates simulator mechanics, not actual strategy performance."
    )

    for i in range(req.n_bets):
        # Synthetic model prob and market price
        true_prob = float(rng.beta(4, 4))  # True probability
        model_prob = float(np.clip(true_prob + rng.normal(0, 0.08), 0.1, 0.9))
        market_price = float(np.clip(true_prob + rng.normal(0, 0.03), 0.1, 0.9))

        breakeven = market_price / (1 - req.fee_rate)
        edge = model_prob - breakeven

        if edge < req.min_edge:
            continue

        # Half-Kelly stake
        kelly = edge / (1 - market_price) * req.kelly_fraction
        stake = min(float(bankroll * kelly), bankroll * 0.10)

        # Simulate outcome
        won = rng.random() < true_prob
        if won:
            pnl = stake * (1 / market_price - 1) * (1 - req.fee_rate)
            n_wins += 1
        else:
            pnl = -stake

        bankroll += pnl
        pnl_series.append(pnl)

        bets.append(
            BetRow(
                contract_id=f"sim_{i:04d}",
                player_name=f"Player {chr(65 + i % 26)}",
                stat_col=["receiving_yards", "passing_yards", "rushing_yards", "receptions"][i % 4],
                threshold=float(rng.choice([49.5, 74.5, 99.5, 249.5, 274.5])),
                direction="yes",
                model_prob=round(model_prob, 4),
                market_price=round(market_price, 4),
                stake=round(stake, 2),
                edge=round(edge, 4),
                outcome=bool(won),
                pnl=round(pnl, 2),
                placed_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        )

        if bankroll <= 0:
            break

    n_bets_placed = len(bets)
    total_pnl = sum(b.pnl for b in bets if b.pnl is not None)
    roi = total_pnl / req.bankroll if req.bankroll > 0 else 0.0

    # Max drawdown
    bk_arr = np.array([req.bankroll] + [req.bankroll + sum(b.pnl for b in bets[:i+1] if b.pnl) for i in range(n_bets_placed)])
    peak = np.maximum.accumulate(bk_arr)
    dd = (peak - bk_arr) / (peak + 1e-9)
    max_dd = float(dd.max())

    return PaperTradingSimResult(
        final_bankroll=round(bankroll, 2),
        total_bets=n_bets_placed,
        wins=n_wins,
        losses=n_bets_placed - n_wins,
        win_rate=round(n_wins / max(n_bets_placed, 1), 4),
        total_pnl=round(total_pnl, 2),
        roi=round(roi, 4),
        max_drawdown=round(max_dd, 4),
        bets=bets[:100],
        disclaimer=disclaimer,
    )


@router.get("/bets", response_model=list[BetRow])
async def get_bet_log(
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[BetRow]:
    """Return stored paper bet log from file.

    Args:
        limit: Maximum bets to return.
    """
    import polars as pl

    bet_log = processed_dir / "paper_bets.parquet"
    if not bet_log.exists():
        return []

    df = pl.read_parquet(str(bet_log)).tail(limit)
    rows = []
    for row in df.to_dicts():
        rows.append(
            BetRow(
                contract_id=str(row.get("contract_id", "")),
                player_name=str(row.get("player_name", "")),
                stat_col=str(row.get("stat_col", "")),
                threshold=float(row.get("threshold", 0)),
                direction=str(row.get("direction", "yes")),
                model_prob=float(row.get("model_prob", 0)),
                market_price=float(row.get("market_price", 0)),
                stake=float(row.get("stake", 0)),
                edge=float(row.get("edge", 0)),
                outcome=row.get("outcome"),
                pnl=row.get("pnl"),
                placed_at=str(row.get("placed_at", "")),
            )
        )
    return rows
