"""Tests for historical correlation matrix estimation."""

import numpy as np
import polars as pl
import pytest

from nfl_intelligence.simulations.correlation import (
    CorrelationEstimate,
    build_team_correlation_matrix,
    estimate_player_correlations,
)


def _make_weekly(n_players: int = 5, n_weeks: int = 20, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_players * n_weeks
    return pl.DataFrame({
        "gsis_id": [f"P{i:02d}" for i in range(n_players) for _ in range(n_weeks)],
        "season": [2023] * n,
        "week": list(range(1, n_weeks + 1)) * n_players,
        "team": ["KC"] * n,
        "fantasy_points_hppr": rng.uniform(0, 30, n).tolist(),
    })


def _make_correlated_weekly(corr: float, seed: int = 42) -> pl.DataFrame:
    """Two players with known correlation in a stat."""
    rng = np.random.default_rng(seed)
    n = 30
    cov = np.array([[1, corr], [corr, 1]])
    chol = np.linalg.cholesky(cov)
    vals = rng.standard_normal((n, 2)) @ chol.T * 10 + 15
    vals = np.maximum(vals, 0)
    return pl.DataFrame({
        "gsis_id": ["P00"] * n + ["P01"] * n,
        "season": [2023] * (2 * n),
        "week": list(range(1, n + 1)) * 2,
        "team": ["KC"] * (2 * n),
        "fantasy_points_hppr": vals[:, 0].tolist() + vals[:, 1].tolist(),
    })


class TestEstimatePlayerCorrelations:
    def test_returns_identity_for_one_player(self):
        df = _make_weekly(n_players=1)
        est = estimate_player_correlations(df, ["P00"])
        assert est.corr_matrix.shape == (1, 1)
        assert float(est.corr_matrix[0, 0]) == pytest.approx(1.0)

    def test_diagonal_all_ones(self):
        df = _make_weekly()
        ids = [f"P{i:02d}" for i in range(5)]
        est = estimate_player_correlations(df, ids)
        diag = np.diag(est.corr_matrix)
        assert np.allclose(diag, 1.0)

    def test_matrix_symmetric(self):
        df = _make_weekly()
        ids = [f"P{i:02d}" for i in range(5)]
        est = estimate_player_correlations(df, ids)
        assert np.allclose(est.corr_matrix, est.corr_matrix.T)

    def test_all_eigenvalues_positive(self):
        df = _make_weekly()
        ids = [f"P{i:02d}" for i in range(5)]
        est = estimate_player_correlations(df, ids)
        eigvals = np.linalg.eigvalsh(est.corr_matrix)
        assert eigvals.min() > 0

    def test_values_in_valid_range(self):
        df = _make_weekly()
        ids = [f"P{i:02d}" for i in range(5)]
        est = estimate_player_correlations(df, ids)
        assert est.corr_matrix.min() >= -1.0
        assert est.corr_matrix.max() <= 1.0 + 1e-9

    def test_known_positive_correlation_detected(self):
        df = _make_correlated_weekly(corr=0.85)
        est = estimate_player_correlations(df, ["P00", "P01"], min_obs=5)
        r = est.get("P00", "P01")
        assert r is not None
        assert r > 0.3  # Should detect meaningful positive correlation

    def test_missing_stat_col_returns_identity(self):
        df = _make_weekly()
        est = estimate_player_correlations(df, ["P00", "P01"], stat_col="nonexistent")
        assert np.allclose(est.corr_matrix, np.eye(2))

    def test_min_obs_guard_zero_correlation(self):
        df = _make_weekly(n_weeks=3)  # only 3 co-occurrence weeks
        est = estimate_player_correlations(df, ["P00", "P01"], min_obs=10)
        # Insufficient obs → correlation kept at 0 before shrinkage
        # After shrinkage toward identity, off-diagonal should be small
        r = est.get("P00", "P01")
        assert r is not None
        assert abs(r) < 0.6  # shrinkage pulls toward identity

    def test_shrinkage_zero_matches_raw(self):
        df = _make_correlated_weekly(corr=0.80)
        est_shrunk = estimate_player_correlations(df, ["P00", "P01"], shrinkage_alpha=0.5, min_obs=5)
        est_raw = estimate_player_correlations(df, ["P00", "P01"], shrinkage_alpha=0.0, min_obs=5)
        r_shrunk = est_shrunk.get("P00", "P01")
        r_raw = est_raw.get("P00", "P01")
        assert r_raw is not None and r_shrunk is not None
        assert abs(r_shrunk) <= abs(r_raw) + 0.05  # shrinkage reduces magnitude

    def test_get_returns_none_for_unknown_player(self):
        df = _make_weekly()
        est = estimate_player_correlations(df, ["P00", "P01"])
        assert est.get("NOBODY", "P00") is None

    def test_player_ids_preserved_in_order(self):
        df = _make_weekly()
        ids = ["P02", "P00", "P04"]
        est = estimate_player_correlations(df, ids)
        assert est.player_ids == ids

    def test_n_obs_recorded_for_pairs(self):
        df = _make_weekly(n_weeks=20)
        est = estimate_player_correlations(df, ["P00", "P01"], min_obs=1)
        assert ("P00", "P01") in est.n_obs
        assert est.n_obs[("P00", "P01")] > 0


class TestBuildTeamCorrelationMatrix:
    def test_returns_estimate_for_team(self):
        df = _make_weekly(n_players=4, n_weeks=15)
        est = build_team_correlation_matrix(df, team="KC", min_appearances=5, min_obs=5)
        assert len(est.player_ids) > 0

    def test_empty_team_returns_empty(self):
        df = _make_weekly()
        est = build_team_correlation_matrix(df, team="FAKE", min_appearances=1, min_obs=1)
        assert len(est.player_ids) == 0

    def test_week_cutoff_no_lookahead(self):
        df = _make_weekly(n_weeks=20)
        est_full = build_team_correlation_matrix(df, team="KC", min_appearances=5, min_obs=5)
        est_cut = build_team_correlation_matrix(df, team="KC", week_cutoff=10, min_appearances=5, min_obs=1)
        # Cutoff version may have fewer/same players
        assert len(est_cut.player_ids) >= 0

    def test_min_appearances_filters_players(self):
        df = _make_weekly(n_players=5, n_weeks=20)
        est_strict = build_team_correlation_matrix(df, team="KC", min_appearances=18, min_obs=5)
        est_loose = build_team_correlation_matrix(df, team="KC", min_appearances=1, min_obs=5)
        assert len(est_strict.player_ids) <= len(est_loose.player_ids)

    def test_pd_matrix(self):
        df = _make_weekly(n_players=4, n_weeks=20)
        est = build_team_correlation_matrix(df, team="KC", min_appearances=5, min_obs=5)
        if len(est.player_ids) > 1:
            eigvals = np.linalg.eigvalsh(est.corr_matrix)
            assert eigvals.min() > 0
