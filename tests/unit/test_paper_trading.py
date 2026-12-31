"""Tests for paper trading simulator."""

from __future__ import annotations

import pytest

from nfl_intelligence.markets.paper_trading import PaperBet, PaperTradingSimulator


def _make_sim(min_edge: float = 0.0) -> PaperTradingSimulator:
    return PaperTradingSimulator(
        initial_bankroll=1000.0,
        kelly_fraction=0.5,
        min_edge=min_edge,
        max_stake_fraction=0.05,
        fee_rate=0.07,
    )


class TestPaperTradingSimulator:
    def test_initial_state(self) -> None:
        sim = _make_sim()
        assert sim.bankroll == pytest.approx(1000.0)
        assert sim.n_bets == 0

    def test_bet_placed_when_edge_positive(self) -> None:
        """High model prob vs low market price should place bet."""
        sim = _make_sim(min_edge=0.01)
        bet = sim.place_bet("C1", "Mahomes", "passing_yards", 299.5, "yes",
                            model_prob=0.70, market_price=0.50)
        assert bet is not None
        assert sim.n_bets == 1

    def test_no_bet_when_edge_below_threshold(self) -> None:
        """Edge below min_edge should not place bet."""
        sim = _make_sim(min_edge=0.10)
        bet = sim.place_bet("C1", "Mahomes", "passing_yards", 299.5, "yes",
                            model_prob=0.52, market_price=0.50)
        assert bet is None
        assert sim.n_bets == 0

    def test_winning_bet_increases_bankroll(self) -> None:
        """Winning bet should increase bankroll."""
        sim = _make_sim(min_edge=0.0)
        bet = sim.place_bet("C1", "Mahomes", "passing_yards", 299.5, "yes",
                            model_prob=0.70, market_price=0.45)
        assert bet is not None
        initial = sim.bankroll
        sim.settle_bet(bet, actual_value=350.0)  # over 299.5 → YES wins
        assert sim.bankroll > initial

    def test_losing_bet_decreases_bankroll(self) -> None:
        """Losing bet should decrease bankroll by stake."""
        sim = _make_sim(min_edge=0.0)
        bet = sim.place_bet("C1", "Mahomes", "passing_yards", 299.5, "yes",
                            model_prob=0.70, market_price=0.45)
        assert bet is not None
        stake = bet.stake
        sim.settle_bet(bet, actual_value=200.0)  # under 299.5 → YES loses
        assert pytest.approx(sim.bankroll, rel=0.001) == 1000.0 - stake

    def test_summary_roi_positive_on_winning_bets(self) -> None:
        """Multiple winning bets should produce positive ROI."""
        sim = _make_sim(min_edge=0.0)
        for _ in range(5):
            bet = sim.place_bet("C1", "Mahomes", "passing_yards", 100.0, "yes",
                                model_prob=0.80, market_price=0.40)
            if bet:
                sim.settle_bet(bet, actual_value=200.0)  # always wins
        summary = sim.summary()
        assert summary["roi"] > 0

    def test_kelly_stake_respects_max_fraction(self) -> None:
        """Stake should never exceed max_stake_fraction * bankroll."""
        sim = _make_sim(min_edge=0.0)
        bet = sim.place_bet("C1", "X", "passing_yards", 100.0, "yes",
                            model_prob=0.99, market_price=0.01)
        if bet:
            assert bet.stake <= 0.05 * 1000.0 + 1e-6

    def test_summary_includes_sharpe(self) -> None:
        """Summary dict should include Sharpe ratio."""
        sim = _make_sim(min_edge=0.0)
        bet = sim.place_bet("C1", "X", "passing_yards", 100.0, "yes",
                            model_prob=0.70, market_price=0.45)
        if bet:
            sim.settle_bet(bet, actual_value=200.0)
        summary = sim.summary()
        assert "sharpe" in summary
        assert "max_drawdown" in summary
