"""Paper trading simulator for prediction market research.

Simulates placing bets on prediction market contracts using model probabilities
vs historical market prices. For research and backtesting ONLY.

IMPORTANT CAVEATS:
  - This is a simulation only. No real money is involved.
  - Historical market prices are rarely available for NFL props.
    When unavailable, we simulate prices using an efficient market
    assumption (market_price = true_prob + noise), which overstates
    the realistic market efficiency.
  - Fill probability and slippage are not modeled.
  - Results do NOT constitute evidence of a profitable strategy.

Simulator tracks:
  - Virtual bankroll evolution over time
  - Kelly-fraction bet sizing (conservative: half-Kelly)
  - Per-bet P&L based on outcome
  - Running Sharpe ratio and max drawdown
  - Bet log for analysis
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
from loguru import logger


@dataclass
class PaperBet:
    """One simulated paper bet.

    Args:
        contract_id (str): Market contract identifier.
        player_name (str): Player involved.
        stat_col (str): Stat category.
        threshold (float): Over/under line.
        direction (str): "yes" (over) or "no" (under).
        model_prob (float): Model's probability of winning.
        market_price (float): Simulated/actual ask price.
        fee_rate (float): Platform fee.
        stake (float): Dollar amount bet.
        edge (float): Model - breakeven probability.
        placed_at (datetime): Bet timestamp.
        outcome (bool | None): True = won, None = pending.
        pnl (float | None): Net P&L after fees.
    """

    contract_id: str
    player_name: str
    stat_col: str
    threshold: float
    direction: str
    model_prob: float
    market_price: float
    fee_rate: float
    stake: float
    edge: float
    placed_at: datetime
    outcome: bool | None = None
    pnl: float | None = None

    def settle(self, actual_value: float) -> None:
        """Settle bet against actual stat value.

        Args:
            actual_value (float): Observed stat value for the game.
        """
        if self.direction == "yes":
            self.outcome = actual_value > self.threshold
        else:
            self.outcome = actual_value <= self.threshold

        if self.outcome:
            # Won: receive stake / market_price, minus fee on profit
            gross_payout = self.stake / self.market_price
            profit = gross_payout - self.stake
            self.pnl = profit - self.fee_rate * profit
        else:
            self.pnl = -self.stake


class PaperTradingSimulator:
    """Simulates prediction market betting using model signals.

    Args:
        initial_bankroll (float): Starting virtual balance.
        kelly_fraction (float): Fraction of Kelly criterion to use (0.5 = half-Kelly).
        min_edge (float): Minimum model edge to place a bet.
        max_stake_fraction (float): Maximum fraction of bankroll per bet.
        fee_rate (float): Default platform fee.
    """

    def __init__(
        self,
        initial_bankroll: float = 1000.0,
        kelly_fraction: float = 0.5,
        min_edge: float = 0.03,
        max_stake_fraction: float = 0.05,
        fee_rate: float = 0.07,
    ) -> None:
        """Initialize paper trading simulator."""
        self._initial_bankroll = initial_bankroll
        self._bankroll = initial_bankroll
        self._kelly_fraction = kelly_fraction
        self._min_edge = min_edge
        self._max_stake_fraction = max_stake_fraction
        self._fee_rate = fee_rate
        self._bets: list[PaperBet] = []
        self._bankroll_history: list[float] = [initial_bankroll]

    @property
    def bankroll(self) -> float:
        """Current virtual bankroll."""
        return self._bankroll

    @property
    def n_bets(self) -> int:
        """Total bets placed."""
        return len(self._bets)

    @property
    def n_settled(self) -> int:
        """Settled bets."""
        return sum(1 for b in self._bets if b.outcome is not None)

    def _kelly_stake(self, edge: float, market_price: float) -> float:
        """Compute half-Kelly stake fraction.

        Kelly fraction = edge / (1 - market_price) for a binary bet.
        Stakes above max_stake_fraction are clipped.

        Args:
            edge (float): P_model - breakeven probability.
            market_price (float): Ask price of the contract.

        Returns:
            Dollar stake to place.
        """
        if edge <= 0:
            return 0.0
        odds = (1.0 - market_price) / market_price  # net odds if YES wins
        kelly = edge / max(odds, 0.01)
        fraction = min(self._kelly_fraction * kelly, self._max_stake_fraction)
        return fraction * self._bankroll

    def place_bet(
        self,
        contract_id: str,
        player_name: str,
        stat_col: str,
        threshold: float,
        direction: str,
        model_prob: float,
        market_price: float,
        fee_rate: float | None = None,
    ) -> PaperBet | None:
        """Evaluate and optionally place a paper bet.

        Args:
            contract_id (str): Market contract ID.
            player_name (str): Player name.
            stat_col (str): Stat column name.
            threshold (float): Over/under line.
            direction (str): "yes" or "no".
            model_prob (float): Model probability of YES outcome.
            market_price (float): Ask price.
            fee_rate (float | None): Override fee rate.

        Returns:
            PaperBet if placed, None if edge below threshold.
        """
        fee = fee_rate if fee_rate is not None else self._fee_rate
        breakeven = market_price / max(1 - fee, 0.01)
        edge = model_prob - breakeven

        if edge < self._min_edge:
            return None

        stake = self._kelly_stake(edge, market_price)
        if stake <= 0 or stake > self._bankroll:
            return None

        bet = PaperBet(
            contract_id=contract_id,
            player_name=player_name,
            stat_col=stat_col,
            threshold=threshold,
            direction=direction,
            model_prob=model_prob,
            market_price=market_price,
            fee_rate=fee,
            stake=stake,
            edge=edge,
            placed_at=datetime.now(timezone.utc).replace(tzinfo=None),
        )
        self._bets.append(bet)
        logger.debug("Paper bet placed: {} {} {:.1f} @ {:.2f} edge={:.2f}",
                     player_name, stat_col, threshold, market_price, edge)
        return bet

    def settle_bet(self, bet: PaperBet, actual_value: float) -> None:
        """Settle a paper bet against actual stat outcome.

        Args:
            bet (PaperBet): The bet to settle.
            actual_value (float): Observed stat value.
        """
        bet.settle(actual_value)
        self._bankroll += bet.pnl  # type: ignore[operator]
        self._bankroll_history.append(self._bankroll)
        logger.debug("Settled {} {} {:.1f}: won={} pnl={:.2f} bankroll={:.2f}",
                     bet.player_name, bet.stat_col, bet.threshold,
                     bet.outcome, bet.pnl, self._bankroll)

    def summary(self) -> dict:
        """Compute performance summary statistics.

        Returns:
            Dict with ROI, win_rate, Sharpe, max_drawdown, etc.
        """
        settled = [b for b in self._bets if b.outcome is not None]
        if not settled:
            return {"n_bets": 0, "n_settled": 0, "roi": None, "win_rate": None}

        pnls = [b.pnl for b in settled]
        stakes = [b.stake for b in settled]
        total_staked = sum(stakes)
        total_pnl = sum(pnls)
        roi = total_pnl / max(total_staked, 1.0)
        win_rate = sum(1 for b in settled if b.outcome) / len(settled)

        # Sharpe: annualize assuming ~16 weeks/season
        pnl_arr = np.array(pnls)
        sharpe = (
            (pnl_arr.mean() / max(pnl_arr.std(), 1e-9)) * np.sqrt(len(pnl_arr))
            if len(pnl_arr) > 1 else 0.0
        )

        # Max drawdown
        equity = np.array(self._bankroll_history)
        running_max = np.maximum.accumulate(equity)
        drawdown = (equity - running_max) / np.maximum(running_max, 1.0)
        max_dd = float(drawdown.min())

        return {
            "n_bets": self.n_bets,
            "n_settled": self.n_settled,
            "total_staked": round(total_staked, 2),
            "total_pnl": round(total_pnl, 2),
            "roi": round(roi, 4),
            "win_rate": round(win_rate, 4),
            "sharpe": round(sharpe, 3),
            "max_drawdown": round(max_dd, 4),
            "final_bankroll": round(self._bankroll, 2),
            "initial_bankroll": self._initial_bankroll,
        }
