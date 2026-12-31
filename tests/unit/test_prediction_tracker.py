"""Tests for prediction snapshot tracker."""

from pathlib import Path

import pytest

from nfl_intelligence.markets.prediction_tracker import (
    PredictionSnapshot,
    load_snapshots,
    save_snapshots,
    snapshot_from_pred_row,
)


class TestSnapshotFromPredRow:
    def test_basic(self):
        s = snapshot_from_pred_row("P00", "receiving_yards", 2024, 5, 72.0, predicted_std=20.0)
        assert s.player_id == "P00"
        assert s.season == 2024
        assert s.week == 5
        assert s.predicted_mean == pytest.approx(72.0, abs=0.001)
        assert "Z" in s.snapshot_at

    def test_prob_over_computed(self):
        s = snapshot_from_pred_row("P00", "receiving_yards", 2024, 5, 80.0, predicted_std=20.0, threshold=74.5)
        assert s.prob_over is not None
        assert 0.4 < s.prob_over < 0.7  # mean > threshold → P > 0.5

    def test_prob_over_none_without_std(self):
        s = snapshot_from_pred_row("P00", "yards", 2024, 1, 70.0, threshold=74.5)
        assert s.prob_over is None

    def test_prob_over_none_without_threshold(self):
        s = snapshot_from_pred_row("P00", "yards", 2024, 1, 70.0, predicted_std=15.0)
        assert s.prob_over is None


class TestSaveAndLoadSnapshots:
    def test_save_and_load(self, tmp_path: Path):
        snapshots = [
            PredictionSnapshot(
                player_id=f"P{i}", stat_col="receiving_yards",
                season=2024, week=i, snapshot_at="2024-01-01T00:00:00Z",
                predicted_mean=70.0 + i, predicted_std=20.0,
                threshold=74.5, prob_over=0.45, actual=None,
            )
            for i in range(5)
        ]
        path = tmp_path / "snapshots.parquet"
        n = save_snapshots(snapshots, path, merge=False)
        assert n == 5
        loaded = load_snapshots(path)
        assert len(loaded) == 5

    def test_merge_deduplication(self, tmp_path: Path):
        s = PredictionSnapshot(
            player_id="P00", stat_col="receiving_yards",
            season=2024, week=1, snapshot_at="2024-01-01T00:00:00Z",
            predicted_mean=70.0, predicted_std=20.0,
            threshold=74.5, prob_over=0.45, actual=None,
        )
        path = tmp_path / "snapshots.parquet"
        save_snapshots([s], path, merge=False)
        # Save again same row → should dedup
        n = save_snapshots([s], path, merge=True)
        loaded = load_snapshots(path)
        assert len(loaded) == 1

    def test_filter_by_player(self, tmp_path: Path):
        snapshots = [
            PredictionSnapshot(
                player_id=f"P{i}", stat_col="yards",
                season=2024, week=1, snapshot_at="2024-01-01Z",
                predicted_mean=70.0, predicted_std=15.0,
                threshold=None, prob_over=None,
            )
            for i in range(3)
        ]
        path = tmp_path / "s.parquet"
        save_snapshots(snapshots, path, merge=False)
        rows = load_snapshots(path, player_id="P01")
        assert all(r["player_id"] == "P01" for r in rows)

    def test_filter_by_stat(self, tmp_path: Path):
        s1 = PredictionSnapshot("P00", "rushing_yards", 2024, 1, "2024Z", 50.0, 10.0, None, None)
        s2 = PredictionSnapshot("P00", "receiving_yards", 2024, 1, "2024Z", 70.0, 15.0, None, None)
        path = tmp_path / "s.parquet"
        save_snapshots([s1, s2], path, merge=False)
        rows = load_snapshots(path, stat_col="rushing_yards")
        assert len(rows) == 1
        assert rows[0]["stat_col"] == "rushing_yards"

    def test_empty_list_returns_zero(self, tmp_path: Path):
        path = tmp_path / "s.parquet"
        n = save_snapshots([], path, merge=False)
        assert n == 0
        assert not path.exists()

    def test_load_missing_path_returns_empty(self, tmp_path: Path):
        rows = load_snapshots(tmp_path / "nonexistent.parquet")
        assert rows == []
