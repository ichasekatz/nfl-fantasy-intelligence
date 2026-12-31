"""Walk-forward market backtesting research script.

Simulates how the prediction model would have performed against
historical market prices (or efficient-market proxies when real
historical prices are unavailable).

IMPORTANT RESEARCH CAVEATS:
  - Real historical Kalshi/Polymarket NFL prices are rarely archived.
  - When no real prices are available, we simulate market prices as:
      market_price = true_prob + noise (noise ~ N(0, 0.05))
    This overestimates market efficiency since real markets often have
    larger mispricings, especially for less-liquid NFL props.
  - Results with simulated prices are NOT representative of real edge.
  - Only historical prices from the actual orderbook are valid for
    realistic backtesting.
  - Paper bets are sized by half-Kelly; fill probability is 100% (unrealistic).
  - No transaction costs beyond fee_rate; no slippage modeled.

Usage:
    uv run python scripts/run_market_backtest.py \\
        --seasons 2021 2022 2023 \\
        --position WR \\
        --stat-col receiving_yards \\
        --output reports/generated/market_backtest.csv

Output:
    CSV with per-bet results (edge, stake, pnl, actual, predicted)
    JSON summary (ROI, Sharpe, max_drawdown, win_rate)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_repo_root = Path(__file__).parents[1]
sys.path.insert(0, str(_repo_root / "src"))

import numpy as np
import pandas as pd
import polars as pl
from loguru import logger

from nfl_intelligence.ensembles import WeightedAverageEnsemble
from nfl_intelligence.evaluation.metrics import compute_mae, compute_spearman
from nfl_intelligence.forecasting.exponential_weighted import ExponentiallyWeightedBaseline
from nfl_intelligence.forecasting.lgbm_forecaster import LightGBMForecaster
from nfl_intelligence.markets.paper_trading import PaperTradingSimulator
from nfl_intelligence.player_models.stat_distributions import StatDistributionModel


def _load_data(seasons: list[int], position: str, stat_col: str) -> pl.DataFrame:
    """Load standardized weekly stats."""
    cache = _repo_root / "data" / "processed" / "standardized_weekly_stats.parquet"
    if cache.exists():
        df = pl.read_parquet(cache)
        return df.filter(
            pl.col("season").is_in(seasons) & (pl.col("position") == position)
        )
    try:
        import nfl_data_py as nfl  # type: ignore[import]
        from nfl_intelligence.ingestion.standardize import standardize_weekly_stats
        raw = nfl.import_weekly_data(seasons)
        df = standardize_weekly_stats(pl.from_pandas(raw))
        return df.filter(pl.col("position") == position)
    except Exception as exc:
        logger.error("Cannot load data: {}", exc)
        sys.exit(1)


def _simulate_market_price(true_prob: float, sigma: float = 0.05, rng: np.random.Generator | None = None) -> float:
    """Simulate an efficient market price around the true probability.

    Args:
        true_prob (float): True probability of outcome.
        sigma (float): Market noise standard deviation.
        rng (np.random.Generator | None): RNG for reproducibility.

    Returns:
        Simulated market price, clamped to [0.05, 0.95].
    """
    if rng is None:
        rng = np.random.default_rng()
    price = true_prob + rng.normal(0, sigma)
    return float(np.clip(price, 0.05, 0.95))


def main() -> None:
    """Run walk-forward market backtesting."""
    parser = argparse.ArgumentParser(description="Market backtesting research")
    parser.add_argument("--seasons", type=int, nargs="+", default=[2021, 2022, 2023])
    parser.add_argument("--position", type=str, default="WR")
    parser.add_argument("--stat-col", type=str, default="receiving_yards")
    parser.add_argument("--threshold", type=float, default=59.5,
                        help="Prop line threshold (default: 59.5)")
    parser.add_argument("--fee-rate", type=float, default=0.07)
    parser.add_argument("--min-edge", type=float, default=0.03,
                        help="Minimum model edge to place paper bet")
    parser.add_argument("--output", type=str, default="reports/generated/market_backtest")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = _repo_root / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading data: seasons={} position={} stat={}",
                args.seasons, args.position, args.stat_col)
    df_full = _load_data(args.seasons, args.position, args.stat_col)

    if args.stat_col not in df_full.columns:
        logger.error("Column {} not found in data", args.stat_col)
        sys.exit(1)

    rng = np.random.default_rng(args.seed)
    sim = PaperTradingSimulator(
        initial_bankroll=1000.0,
        min_edge=args.min_edge,
        fee_rate=args.fee_rate,
    )

    test_season = max(args.seasons)
    train_seasons = [s for s in args.seasons if s < test_season]
    val_season = max(train_seasons)

    exclude = {"gsis_id", "player_name", "season", "week", "team", "position",
               "opponent", "game_id", args.stat_col, "available_at"}
    feature_cols = [c for c in df_full.columns
                    if c not in exclude and df_full[c].dtype in
                    (pl.Float32, pl.Float64, pl.Int32, pl.Int64)]

    def _xy(seasons_filter):
        d = df_full.filter(pl.col("season").is_in(seasons_filter) & pl.col(args.stat_col).is_not_null())
        X = d.select(feature_cols).fill_null(0).to_numpy()
        y = d[args.stat_col].fill_null(0).to_numpy()
        return X, y, d

    X_tr, y_tr, _ = _xy([s for s in train_seasons if s != val_season])
    X_val, y_val, _ = _xy([val_season])
    X_te, y_te, test_df = _xy([test_season])

    # Train models
    ewm = ExponentiallyWeightedBaseline()
    lgbm = LightGBMForecaster()
    ensemble = WeightedAverageEnsemble(base_models=[ewm, lgbm])
    ensemble.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, feature_names=feature_cols)

    dist_model = StatDistributionModel(stat_col=args.stat_col)
    dist_model.fit(X_tr, y_tr, X_val=X_val, y_val=y_val, feature_names=feature_cols)

    y_pred = ensemble.predict(X_te)
    mae = compute_mae(y_te, y_pred)
    spearman = compute_spearman(y_te, y_pred)
    logger.info("Test MAE={:.2f} Spearman={:.3f}", mae, spearman)

    # Walk forward: for each test game, simulate a market and optionally bet
    dists = dist_model.predict_distribution(X_te, thresholds=[args.threshold])
    bet_log = []

    for i, (dist, row) in enumerate(zip(dists, test_df.iter_rows(named=True))):
        player = row.get("player_name", "unknown")
        actual = float(y_te[i])
        model_prob = dist.prob_over(args.threshold)

        # Simulated market price (true_prob = Gaussian P(actual > threshold) across games)
        # We use model_prob as a proxy for true_prob since we don't have real prices
        market_price = _simulate_market_price(model_prob, sigma=0.05, rng=rng)

        bet = sim.place_bet(
            contract_id=f"{row.get('season')}_W{row.get('week')}_{player}",
            player_name=player,
            stat_col=args.stat_col,
            threshold=args.threshold,
            direction="yes",
            model_prob=model_prob,
            market_price=market_price,
        )

        if bet is not None:
            sim.settle_bet(bet, actual_value=actual)
            bet_log.append({
                "player": player,
                "season": row.get("season"),
                "week": row.get("week"),
                "actual": actual,
                "model_prob": round(model_prob, 4),
                "market_price": round(market_price, 4),
                "stake": round(bet.stake, 2),
                "edge": round(bet.edge, 4),
                "outcome": bet.outcome,
                "pnl": round(bet.pnl, 2),
                "bankroll": round(sim.bankroll, 2),
            })

    summary = sim.summary()

    # Save bet log
    if bet_log:
        log_df = pd.DataFrame(bet_log)
        log_path = output_dir / f"{args.position}_{args.stat_col}_bet_log.csv"
        log_df.to_csv(log_path, index=False)
        logger.info("Bet log saved: {} bets → {}", len(bet_log), log_path)

    # Save summary
    summary_path = output_dir / f"{args.position}_{args.stat_col}_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"model": {"mae": round(mae, 2), "spearman": round(spearman, 3)},
                   "paper_trading": summary,
                   "caveats": [
                       "Market prices are SIMULATED (model_prob + noise) — NOT real historical prices",
                       "Results do not constitute evidence of a profitable real-money strategy",
                       "Fill probability is 100% in simulation (unrealistic)",
                       "No slippage or liquidity constraints modeled",
                   ]}, f, indent=2)
    logger.info("Summary saved: {}", summary_path)

    print("\n" + "=" * 60)
    print(f"MARKET BACKTEST: {args.position} / {args.stat_col} (threshold={args.threshold})")
    print("=" * 60)
    print(f"Model MAE: {mae:.2f}  Spearman: {spearman:.3f}")
    print(f"Paper bets: {summary.get('n_settled', 0)} settled / {summary.get('n_bets', 0)} placed")
    print(f"Win rate: {100*summary.get('win_rate', 0):.1f}%")
    print(f"ROI: {100*summary.get('roi', 0):.2f}%")
    print(f"Sharpe: {summary.get('sharpe', 0):.3f}")
    print(f"Max drawdown: {100*summary.get('max_drawdown', 0):.1f}%")
    print(f"Final bankroll: ${summary.get('final_bankroll', 1000):.2f}")
    print("\n⚠️  SIMULATED PRICES — NOT REAL MARKET RESULTS")
    print("=" * 60)


if __name__ == "__main__":
    main()
