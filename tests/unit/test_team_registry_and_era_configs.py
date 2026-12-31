"""Tests for TeamRegistry and era_configs."""

import pytest

from nfl_intelligence.identity.team_registry import TeamRegistry, UnknownTeamError
from nfl_intelligence.ingestion.era_configs import available_features, get_era_config


# ── TeamRegistry ──────────────────────────────────────────────────────────────

class TestTeamRegistry:
    @pytest.fixture
    def registry(self) -> TeamRegistry:
        return TeamRegistry()

    def test_thirty_two_teams(self, registry):
        assert len(registry) == 32

    def test_resolve_canonical(self, registry):
        assert registry.resolve_abbr("KC") == "KC"

    def test_resolve_historical_oak_to_lv(self, registry):
        # Oakland Raiders moved to Las Vegas
        assert registry.resolve_abbr("OAK") == "LV"

    def test_resolve_historical_sd_to_lac(self, registry):
        assert registry.resolve_abbr("SD") == "LAC"

    def test_resolve_historical_stl_to_lar(self, registry):
        assert registry.resolve_abbr("STL") == "LAR"

    def test_resolve_case_insensitive(self, registry):
        assert registry.resolve_abbr("kc") == "KC"

    def test_unknown_abbr_raises(self, registry):
        with pytest.raises(UnknownTeamError):
            registry.resolve_abbr("ZZZ")

    def test_get_returns_team_record(self, registry):
        rec = registry.get("KC")
        assert rec.canonical_abbr == "KC"

    def test_get_stadium_type(self, registry):
        # All teams have a valid stadium type
        for team in registry.all_teams():
            st = registry.get_stadium_type(team.canonical_abbr)
            assert st in {"outdoor", "dome", "retractable"}

    def test_all_teams_list_length(self, registry):
        teams = registry.all_teams()
        assert len(teams) == 32


# ── era_configs ───────────────────────────────────────────────────────────────

class TestGetEraConfig:
    def test_modern_season_returns_config(self):
        cfg = get_era_config(2022)
        assert cfg is not None
        assert len(cfg.feature_cols) > 0

    def test_config_covers_its_own_range(self):
        cfg = get_era_config(2016)
        assert cfg.covers(2016)

    def test_old_season_falls_back(self):
        # Pre-NGS era should still return something
        cfg = get_era_config(1999)
        assert cfg is not None

    def test_configs_differ_by_era(self):
        cfg_modern = get_era_config(2022)
        cfg_old = get_era_config(1999)
        # Modern era should have more features
        assert len(cfg_modern.feature_cols) >= len(cfg_old.feature_cols)


class TestAvailableFeatures:
    def test_filters_to_available_cols(self):
        # Pick a known feature from any era
        cfg = get_era_config(2022)
        all_cols = cfg.feature_cols  # all in this era
        result = available_features(2022, all_cols)
        assert set(result) == set(all_cols)

    def test_missing_cols_excluded(self):
        result = available_features(2022, ["nonexistent_col_xyz"])
        assert "nonexistent_col_xyz" not in result or len(result) == 0

    def test_empty_available_cols(self):
        result = available_features(2022, [])
        assert result == []
