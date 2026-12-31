"""Unit tests for point-in-time leakage detection."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from nfl_intelligence.validation.leakage_checks import (
    LeakageCheckError,
    assert_rolling_window_safe,
    check_no_future_stats,
    required_availability_lag,
)


class TestRequiredAvailabilityLag:
    """Tests for publication lag registry."""

    def test_known_data_types_return_lag(self):
        """Known data types return a non-negative lag in hours."""
        for dt in ["play_by_play", "weekly_stats", "injuries", "pff_grades"]:
            lag = required_availability_lag(dt)
            assert lag >= 0

    def test_unknown_data_type_raises(self):
        """Unknown data type raises KeyError."""
        with pytest.raises(KeyError):
            required_availability_lag("not_a_real_type")


class TestCheckNoFutureStats:
    """Tests for future-stats leakage detection."""

    def test_raises_when_data_available_after_prediction(self):
        """Data with available_at after prediction_timestamp raises."""
        prediction_ts = datetime(2023, 11, 1, 9, 0)
        df = pl.DataFrame({
            "player_id": ["p1"],
            "fantasy_points": [22.5],
            "available_at": [datetime(2023, 11, 3, 10, 0)],  # 2 days after prediction
        })
        with pytest.raises(LeakageCheckError):
            check_no_future_stats(df, prediction_ts)

    def test_passes_when_data_available_before_prediction(self):
        """Data available before prediction_timestamp passes without error."""
        prediction_ts = datetime(2023, 11, 7, 9, 0)
        df = pl.DataFrame({
            "player_id": ["p1"],
            "fantasy_points": [22.5],
            "available_at": [datetime(2023, 11, 3, 10, 0)],  # 4 days before
        })
        # Should not raise
        check_no_future_stats(df, prediction_ts)

    def test_warns_and_skips_when_column_missing(self, caplog):
        """Missing available_at column logs a warning and does not raise."""
        prediction_ts = datetime(2023, 11, 7, 9, 0)
        df = pl.DataFrame({"player_id": ["p1"], "fantasy_points": [22.5]})
        # Should not raise, but should warn
        check_no_future_stats(df, prediction_ts)


class TestAssertRollingWindowSafe:
    """Tests for rolling-window publication lag checks."""

    def test_too_recent_event_raises(self):
        """An event too recent for the data type's lag raises."""
        prediction_ts = datetime(2023, 11, 7, 9, 0)
        # weekly_stats requires 48h lag; event was 24h ago — not safe
        event_ts = prediction_ts - timedelta(hours=24)
        with pytest.raises(LeakageCheckError):
            assert_rolling_window_safe(
                "pts_L3_mean", "weekly_stats", prediction_ts, event_ts
            )

    def test_old_enough_event_passes(self):
        """An event old enough for the lag passes without error."""
        prediction_ts = datetime(2023, 11, 7, 9, 0)
        # weekly_stats requires 48h; event was 72h ago — safe
        event_ts = prediction_ts - timedelta(hours=72)
        # Should not raise
        assert_rolling_window_safe(
            "pts_L3_mean", "weekly_stats", prediction_ts, event_ts
        )
