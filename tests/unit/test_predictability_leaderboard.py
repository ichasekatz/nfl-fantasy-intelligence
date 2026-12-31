"""Tests for predictability leaderboard / skill score computation."""

import numpy as np
import pytest

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

pytestmark = pytest.mark.skipif(not HAS_POLARS, reason="polars required")

from nfl_intelligence.evaluation.predictability_leaderboard import (
    build_full_leaderboard,
    build_stat_leaderboard,
    compute_player_skill_scores,
)


def _make_df(n_players: int = 5, n_games: int = 20, seed: int = 0) -> "pl.DataFrame":
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_players):
        true_mean = rng.uniform(30, 100)
        for _ in range(n_games):
            actual = max(0.0, rng.normal(true_mean, 20))
            # Good prediction: low noise
            pred = max(0.0, actual + rng.normal(0, 5))
            rows.append({
                "player_id": f"P{pid:02d}",
                "receiving_yards": actual,
                "pred_receiving_yards": pred,
                "pred_receiving_yards_std": 20.0,
            })
    return pl.DataFrame(rows)


class TestComputePlayerSkillScores:
    def test_basic(self):
        df = _make_df(n_players=3, n_games=15)
        rows = compute_player_skill_scores(
            df, "pred_receiving_yards", "receiving_yards",
            player_col="player_id", min_games=5,
        )
        assert len(rows) == 3
        for r in rows:
            assert "skill_score" in r
            assert "mae_model" in r
            assert "mae_baseline" in r

    def test_skill_positive_for_good_preds(self):
        # Perfect prediction → skill_score ≈ 1.0
        rng = np.random.default_rng(1)
        actuals = rng.normal(70, 20, 50).tolist()
        df = pl.DataFrame({
            "player_id": ["P00"] * 50,
            "stat": actuals,
            "pred_stat": actuals,  # perfect
        })
        rows = compute_player_skill_scores(df, "pred_stat", "stat", player_col="player_id")
        assert rows[0]["skill_score"] > 0.9

    def test_missing_pred_col_returns_empty(self):
        df = _make_df()
        rows = compute_player_skill_scores(df, "pred_nonexistent", "receiving_yards")
        assert rows == []

    def test_min_games_filters(self):
        df = _make_df(n_players=3, n_games=5)
        rows = compute_player_skill_scores(
            df, "pred_receiving_yards", "receiving_yards",
            player_col="player_id", min_games=10,
        )
        assert rows == []

    def test_sorted_by_skill_desc(self):
        df = _make_df(n_players=5, n_games=20)
        rows = compute_player_skill_scores(
            df, "pred_receiving_yards", "receiving_yards", player_col="player_id"
        )
        skills = [r["skill_score"] for r in rows]
        assert skills == sorted(skills, reverse=True)

    def test_crps_computed_when_std_available(self):
        df = _make_df(n_players=2, n_games=20)
        rows = compute_player_skill_scores(
            df, "pred_receiving_yards", "receiving_yards",
            std_col="pred_receiving_yards_std", player_col="player_id",
        )
        assert all(r["crps"] is not None for r in rows)

    def test_crps_none_without_std(self):
        df = _make_df(n_players=2, n_games=20)
        rows = compute_player_skill_scores(
            df, "pred_receiving_yards", "receiving_yards",
            std_col=None, player_col="player_id",
        )
        assert all(r["crps"] is None for r in rows)


class TestBuildStatLeaderboard:
    def test_adds_stat_col_field(self):
        df = _make_df(n_players=3, n_games=10)
        rows = build_stat_leaderboard(df, "receiving_yards", player_col="player_id")
        for r in rows:
            assert r["stat_col"] == "receiving_yards"

    def test_missing_stat_returns_empty(self):
        df = _make_df()
        rows = build_stat_leaderboard(df, "nonexistent_stat")
        assert rows == []


class TestBuildFullLeaderboard:
    def test_multiple_stats(self):
        rng = np.random.default_rng(42)
        n = 15
        df = pl.DataFrame({
            "player_id": [f"P{i%3:02d}" for i in range(n)],
            "yards": rng.uniform(0, 100, n).tolist(),
            "pred_yards": rng.uniform(0, 100, n).tolist(),
            "receptions": rng.uniform(0, 10, n).tolist(),
            "pred_receptions": rng.uniform(0, 10, n).tolist(),
        })
        rows = build_full_leaderboard(df, ["yards", "receptions"], player_col="player_id", min_games=3)
        stat_cols = {r["stat_col"] for r in rows}
        assert "yards" in stat_cols
        assert "receptions" in stat_cols

    def test_global_sort(self):
        df = _make_df(n_players=4, n_games=15)
        rows = build_full_leaderboard(df, ["receiving_yards"], player_col="player_id")
        skills = [r["skill_score"] for r in rows]
        assert skills == sorted(skills, reverse=True)
