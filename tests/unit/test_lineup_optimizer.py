"""Tests for DFS lineup optimizer (Phase G extension, research only)."""

import pytest

from nfl_intelligence.optimization.lineup_optimizer import (
    LineupResult,
    PlayerSlate,
    build_lineup_greedy,
    slate_summary,
    validate_lineup,
)


def _make_slate(n_qb=3, n_rb=6, n_wr=8, n_te=4, n_dst=4, salary_base=5000) -> list[PlayerSlate]:
    slate = []
    counter = 0
    for pos, count in [("QB", n_qb), ("RB", n_rb), ("WR", n_wr), ("TE", n_te), ("DST", n_dst)]:
        for i in range(count):
            proj = {"QB": 24.0, "RB": 15.0, "WR": 13.0, "TE": 11.0, "DST": 9.0}[pos]
            salary_step = 500 * i
            slate.append(PlayerSlate(
                player_id=f"{pos}-{i:02d}",
                player_name=f"{pos} Player {i}",
                position=pos,
                team=f"T{i % 8:02d}",
                salary=salary_base + salary_step,
                projected_points=proj - i * 0.5,
            ))
            counter += 1
    return slate


class TestBuildLineupGreedy:
    def test_returns_lineup_result(self):
        slate = _make_slate()
        result = build_lineup_greedy(slate)
        assert isinstance(result, LineupResult)

    def test_valid_lineup_produced(self):
        slate = _make_slate()
        result = build_lineup_greedy(slate)
        assert result.is_valid, result.validation_error

    def test_exactly_nine_players(self):
        slate = _make_slate()
        result = build_lineup_greedy(slate)
        if result.is_valid:
            assert len(result.players) == 9

    def test_total_salary_within_cap(self):
        slate = _make_slate()
        result = build_lineup_greedy(slate)
        assert result.total_salary <= 50_000

    def test_includes_one_qb(self):
        slate = _make_slate()
        result = build_lineup_greedy(slate)
        if result.is_valid:
            qbs = [p for p in result.players if p.position == "QB"]
            assert len(qbs) == 1

    def test_projected_points_positive(self):
        slate = _make_slate()
        result = build_lineup_greedy(slate)
        assert result.total_projected_points > 0

    def test_exclusion_removes_player(self):
        slate = _make_slate()
        exclude_id = slate[0].player_id
        result = build_lineup_greedy(slate, exclude_players=[exclude_id])
        player_ids = [p.player_id for p in result.players]
        assert exclude_id not in player_ids

    def test_lock_forces_player_in(self):
        slate = _make_slate()
        lock_id = slate[0].player_id  # first QB
        result = build_lineup_greedy(slate, lock_players=[lock_id])
        player_ids = [p.player_id for p in result.players]
        assert lock_id in player_ids


class TestValidateLineup:
    def test_valid_nine_player_lineup(self):
        slate = _make_slate()
        result = build_lineup_greedy(slate)
        validated = validate_lineup(result)
        # If build succeeded, should still be valid
        assert validated.is_valid == result.is_valid

    def test_over_salary_cap_invalid(self):
        lineup = LineupResult()
        # Add a player with very high salary
        p = PlayerSlate("P01", "X", "QB", "T1", salary=60_000, projected_points=30.0)
        lineup.add_player(p)
        result = validate_lineup(lineup)
        assert not result.is_valid
        assert "cap" in result.validation_error.lower()

    def test_too_few_players_invalid(self):
        lineup = LineupResult()
        p = PlayerSlate("P01", "X", "QB", "T1", salary=5000, projected_points=20.0)
        lineup.add_player(p)
        result = validate_lineup(lineup)
        assert not result.is_valid


class TestSlateSummary:
    def test_returns_dict(self):
        slate = _make_slate()
        summary = slate_summary(slate)
        assert isinstance(summary, dict)

    def test_total_players_correct(self):
        slate = _make_slate(n_qb=3, n_rb=4, n_wr=5, n_te=3, n_dst=2)
        summary = slate_summary(slate)
        assert summary["total_players"] == 17

    def test_per_position_has_count(self):
        slate = _make_slate()
        summary = slate_summary(slate)
        for pos in ("QB", "RB", "WR", "TE", "DST"):
            assert "count" in summary[pos]

    def test_avg_salary_non_negative(self):
        slate = _make_slate()
        summary = slate_summary(slate)
        for pos in ("QB", "RB", "WR", "TE", "DST"):
            if summary[pos]["count"] > 0:
                assert summary[pos]["avg_salary"] > 0
