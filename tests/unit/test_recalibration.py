"""Tests for ConformalQuantileCalibrator."""

from __future__ import annotations

import numpy as np
import pytest

from nfl_intelligence.calibration.recalibration import ConformalQuantileCalibrator


class TestConformalQuantileCalibrator:
    def test_fit_sets_q_hat(self) -> None:
        """fit() should set a finite q_hat."""
        y = np.array([5.0, 10.0, 15.0, 20.0, 25.0])
        q_lo = y - 3.0
        q_hi = y + 3.0
        calib = ConformalQuantileCalibrator(nominal_coverage=0.80)
        calib.fit(y, q_lo, q_hi)
        assert calib.q_hat is not None
        assert np.isfinite(calib.q_hat)

    def test_predict_widens_narrow_intervals(self) -> None:
        """When intervals under-cover, CQR should produce positive q_hat (wider)."""
        # Make intervals that miss many observations (too narrow)
        rng = np.random.default_rng(7)
        y = rng.uniform(0, 30, 100)
        # Deliberately too-tight: intervals of width 0.1 centered on mean (not y)
        q_lo = np.full(100, 14.9)
        q_hi = np.full(100, 15.1)
        calib = ConformalQuantileCalibrator()
        calib.fit(y, q_lo, q_hi)
        # q_hat must be positive when intervals miss points
        assert calib.q_hat > 0
        # Resulting intervals should be wider than raw
        orig_width = 0.2
        new_lo, new_hi = calib.predict(np.full(5, 10.0), np.full(5, 15.0))
        assert ((new_hi - new_lo) > orig_width).all()

    def test_predict_raises_before_fit(self) -> None:
        """predict() before fit() should raise RuntimeError."""
        calib = ConformalQuantileCalibrator()
        with pytest.raises(RuntimeError, match="fit"):
            calib.predict(np.zeros(5), np.ones(5))

    def test_returns_self(self) -> None:
        """fit() should return self for chaining."""
        y = np.ones(10)
        calib = ConformalQuantileCalibrator()
        result = calib.fit(y, y - 1, y + 1)
        assert result is calib

    def test_coverage_reaches_target_on_undercovering_intervals(self) -> None:
        """CQR should bring undercovering intervals up to ~80% on the test set."""
        rng = np.random.default_rng(42)
        # Intervals that only cover ~13% (±2 around 15 for uniform[0,30])
        y_val = rng.uniform(0, 30, 500)
        q_lo_val = np.full(500, 13.0)
        q_hi_val = np.full(500, 17.0)

        y_test = rng.uniform(0, 30, 500)
        q_lo_test = np.full(500, 13.0)
        q_hi_test = np.full(500, 17.0)

        raw_cov = ((y_test >= q_lo_test) & (y_test <= q_hi_test)).mean()
        assert raw_cov < 0.5  # confirm undercovering

        calib = ConformalQuantileCalibrator(nominal_coverage=0.80)
        calib.fit(y_val, q_lo_val, q_hi_val)
        cal_lo, cal_hi = calib.predict(q_lo_test, q_hi_test)
        cal_cov = ((y_test >= cal_lo) & (y_test <= cal_hi)).mean()

        # Coverage should be substantially higher than raw
        assert cal_cov > raw_cov + 0.3
