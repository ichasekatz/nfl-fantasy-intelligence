"""Unit tests for walk-forward backtesting framework."""

from __future__ import annotations

import numpy as np
import pytest

from nfl_intelligence.evaluation.backtesting import (
    WalkForwardSplit,
    generate_walk_forward_splits,
)


class TestGenerateWalkForwardSplits:
    """Tests for split generation logic."""

    def test_minimum_splits_require_enough_seasons(self):
        """With min_train_seasons=3, need at least 5 seasons total."""
        seasons = [2018, 2019, 2020, 2021, 2022]
        splits = generate_walk_forward_splits(seasons, min_train_seasons=3)
        # test=2022 (val=2021, train=[2018,2019,2020]) is the only valid split
        assert len(splits) == 1
        assert splits[0].test_season == 2022

    def test_no_splits_when_too_few_seasons(self):
        """Fewer seasons than minimum yields empty list."""
        splits = generate_walk_forward_splits([2020, 2021], min_train_seasons=3)
        assert splits == []

    def test_split_label_format(self):
        """Split label includes train/val/test information."""
        seasons = [2018, 2019, 2020, 2021, 2022]
        splits = generate_walk_forward_splits(seasons, min_train_seasons=3)
        label = splits[0].label
        assert "2022" in label
        assert "val" in label

    def test_train_seasons_exclude_val_and_test(self):
        """Train seasons never overlap with val or test seasons."""
        seasons = list(range(2015, 2024))
        splits = generate_walk_forward_splits(seasons, min_train_seasons=2)
        for split in splits:
            assert split.val_season not in split.train_seasons
            assert split.test_season not in split.train_seasons
            assert split.test_season != split.val_season

    def test_splits_are_in_chronological_order(self):
        """Test seasons increase monotonically across splits."""
        seasons = list(range(2015, 2024))
        splits = generate_walk_forward_splits(seasons, min_train_seasons=2)
        test_seasons = [s.test_season for s in splits]
        assert test_seasons == sorted(test_seasons)
