"""Tests for PlayerRegistry — cross-provider identity resolution."""

import json
import tempfile
from pathlib import Path

import polars as pl
import pytest

from nfl_intelligence.identity.player_registry import (
    PlayerNotFoundError,
    PlayerRecord,
    PlayerRegistry,
)


def _make_roster() -> pl.DataFrame:
    return pl.DataFrame({
        "gsis_id": ["ABC001", "ABC002", "ABC003"],
        "player_name": ["Justin Jefferson", "Davante Adams", "Cooper Kupp"],
        "position": ["WR", "WR", "WR"],
        "team": ["MIN", "LV", "LAR"],
        "season": [2023, 2023, 2023],
        "pfr_id": ["JeffJu01", "AdamDa01", "KuppCo01"],
    })


class TestPlayerRegistryLoad:
    def test_loads_from_roster(self):
        reg = PlayerRegistry()
        reg.load_from_nfl_data_py(_make_roster())
        assert len(reg) == 3

    def test_resolve_gsis_id(self):
        reg = PlayerRegistry()
        reg.load_from_nfl_data_py(_make_roster())
        cid = reg.resolve_gsis_id("ABC001")
        assert cid == "ABC001"

    def test_resolve_unknown_gsis(self):
        reg = PlayerRegistry()
        reg.load_from_nfl_data_py(_make_roster())
        assert reg.resolve_gsis_id("UNKNOWN") is None

    def test_get_player_record(self):
        reg = PlayerRegistry()
        reg.load_from_nfl_data_py(_make_roster())
        cid = reg.resolve_gsis_id("ABC002")
        rec = reg.get(cid)
        assert rec.name == "Davante Adams"
        assert rec.position == "WR"

    def test_get_unknown_raises(self):
        reg = PlayerRegistry()
        with pytest.raises(PlayerNotFoundError):
            reg.get("NONEXISTENT")


class TestPlayerRegistryNameResolution:
    def test_resolve_exact_name_team(self):
        reg = PlayerRegistry()
        reg.load_from_nfl_data_py(_make_roster())
        cid = reg.resolve_name_team("Justin Jefferson", "MIN", 2023)
        assert cid == "ABC001"

    def test_resolve_fuzzy_name(self):
        reg = PlayerRegistry()
        reg.load_from_nfl_data_py(_make_roster())
        cid = reg.resolve_name_team("Jefferson", "MIN", 2023)
        assert cid == "ABC001"

    def test_no_match_returns_none(self):
        reg = PlayerRegistry()
        reg.load_from_nfl_data_py(_make_roster())
        cid = reg.resolve_name_team("Tom Brady", "TB", 2023)
        assert cid is None

    def test_ambiguous_returns_none(self):
        # Two players with similar names — fuzzy should not resolve
        df = pl.DataFrame({
            "gsis_id": ["X001", "X002"],
            "player_name": ["John Smith", "John Smithson"],
            "position": ["RB", "RB"],
            "team": ["KC", "KC"],
            "season": [2023, 2023],
        })
        reg = PlayerRegistry()
        reg.load_from_nfl_data_py(df)
        cid = reg.resolve_name_team("john", "KC", 2023)
        assert cid is None  # ambiguous


class TestPlayerRegistrySaveLoad:
    def test_round_trip(self):
        reg = PlayerRegistry()
        reg.load_from_nfl_data_py(_make_roster())

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "registry.json"
            reg.save(path)
            loaded = PlayerRegistry.load(path)

        assert len(loaded) == 3
        rec = loaded.get("ABC001")
        assert rec.name == "Justin Jefferson"

    def test_save_valid_json(self):
        reg = PlayerRegistry()
        reg.load_from_nfl_data_py(_make_roster())

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "registry.json"
            reg.save(path)
            data = json.loads(path.read_text())

        assert len(data) == 3
        assert "ABC001" in data
