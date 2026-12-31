"""Tests for offensive coordinator tendency modeling."""

import numpy as np
import polars as pl
import pytest

from nfl_intelligence.coaching.oc_tendencies import OcTendencyProfile, build_oc_tendency_profiles


def _make_weekly_stats(n_teams: int = 8, n_weeks: int = 10, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(n_teams)]
    rows = []
    positions = ["QB", "WR", "WR", "RB", "TE"]
    for week in range(1, n_weeks + 1):
        for t, opp in zip(teams[:n_teams // 2], teams[n_teams // 2:]):
            for team, opponent in [(t, opp), (opp, t)]:
                for pos in positions:
                    rows.append({
                        "gsis_id": f"{team}_{pos}_{week}",
                        "season": 2023,
                        "week": week,
                        "team": team,
                        "opponent": opponent,
                        "position": pos,
                        "passing_yards": float(rng.integers(180, 380)) if pos == "QB" else 0.0,
                        "rushing_yards": float(rng.integers(0, 100)),
                        "receiving_yards": float(rng.integers(10, 100)) if pos != "QB" else 0.0,
                        "passing_attempts": float(rng.integers(25, 45)) if pos == "QB" else 0.0,
                        "carries": float(rng.integers(5, 20)) if pos == "RB" else 0.0,
                    })
    return pl.DataFrame(rows)


class TestBuildOcTendencyProfiles:
    def test_returns_dict(self):
        df = _make_weekly_stats()
        result = build_oc_tendency_profiles(df, season=2023)
        assert isinstance(result, dict)

    def test_all_teams_present(self):
        df = _make_weekly_stats(n_teams=8)
        result = build_oc_tendency_profiles(df, season=2023)
        assert len(result) == 8

    def test_all_values_profile_type(self):
        df = _make_weekly_stats()
        result = build_oc_tendency_profiles(df, season=2023)
        for v in result.values():
            assert isinstance(v, OcTendencyProfile)

    def test_pass_rate_in_range(self):
        df = _make_weekly_stats()
        result = build_oc_tendency_profiles(df, season=2023)
        for v in result.values():
            assert 0.0 <= v.pass_rate <= 1.0

    def test_fractions_in_range(self):
        df = _make_weekly_stats()
        result = build_oc_tendency_profiles(df, season=2023)
        for v in result.values():
            assert 0.0 <= v.targets_to_wr <= 1.0
            assert 0.0 <= v.targets_to_te <= 1.0
            assert 0.0 <= v.targets_to_rb <= 1.0

    def test_pass_heavy_flag_consistent(self):
        df = _make_weekly_stats()
        result = build_oc_tendency_profiles(df, season=2023)
        for v in result.values():
            if v.pass_rate > 0.60:
                assert v.is_pass_heavy
            if v.pass_rate < 0.45:
                assert v.is_run_heavy

    def test_week_cutoff_no_lookahead(self):
        df = _make_weekly_stats(n_weeks=10)
        result_full = build_oc_tendency_profiles(df, season=2023)
        result_cut = build_oc_tendency_profiles(df, season=2023, week_cutoff=5)
        for team in result_cut:
            assert result_cut[team].weeks_observed <= result_full[team].weeks_observed

    def test_min_weeks_note_set(self):
        df = _make_weekly_stats(n_weeks=3)
        result = build_oc_tendency_profiles(df, season=2023, min_weeks=5)
        for v in result.values():
            assert v.note == "insufficient_data"

    def test_enough_weeks_no_note(self):
        df = _make_weekly_stats(n_weeks=10)
        result = build_oc_tendency_profiles(df, season=2023, min_weeks=4)
        for v in result.values():
            assert v.note == ""

    def test_empty_season_returns_empty(self):
        df = _make_weekly_stats()
        result = build_oc_tendency_profiles(df, season=2099)
        assert result == {}

    def test_missing_required_column_returns_empty(self):
        df = _make_weekly_stats().drop("position")
        result = build_oc_tendency_profiles(df, season=2023)
        assert result == {}

    def test_yards_per_pass_positive(self):
        df = _make_weekly_stats()
        result = build_oc_tendency_profiles(df, season=2023)
        for v in result.values():
            assert v.yards_per_pass >= 0.0

    def test_trailing_pass_rate_exceeds_leading(self):
        df = _make_weekly_stats()
        result = build_oc_tendency_profiles(df, season=2023)
        for v in result.values():
            # Trailing teams pass more (heuristic 1.10x applied)
            assert v.pass_rate_trailing >= v.pass_rate_leading


class TestOcTendencyProfile:
    def test_dataclass_defaults(self):
        profile = OcTendencyProfile()
        assert profile.pass_rate == 0.55
        assert not profile.is_pass_heavy
        assert not profile.is_run_heavy

    def test_pass_heavy_flag(self):
        profile = OcTendencyProfile(pass_rate=0.65, is_pass_heavy=True)
        assert profile.is_pass_heavy

    def test_run_heavy_flag(self):
        profile = OcTendencyProfile(pass_rate=0.40, is_run_heavy=True)
        assert profile.is_run_heavy
