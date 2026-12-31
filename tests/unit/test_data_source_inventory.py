"""Tests for data source inventory registry."""

import pytest

from nfl_intelligence.ingestion.data_source_inventory import (
    DataSourceRecord,
    data_source_inventory,
    generate_inventory_report,
)


class TestInventoryRegistry:
    def test_non_empty(self):
        assert len(data_source_inventory) > 0

    def test_all_records_typed(self):
        for rec in data_source_inventory:
            assert isinstance(rec, DataSourceRecord)

    def test_required_fields_set(self):
        for rec in data_source_inventory:
            assert rec.name, f"Empty name: {rec}"
            assert rec.provider, f"Empty provider: {rec}"
            assert rec.url, f"Empty url: {rec}"

    def test_priority_in_range(self):
        for rec in data_source_inventory:
            assert 1 <= rec.integration_priority <= 5, f"Bad priority: {rec.name}"

    def test_validation_status_values(self):
        valid = {"verified", "unverified", "partially_verified"}
        for rec in data_source_inventory:
            assert rec.validation_status in valid, f"Bad status: {rec.name}"

    def test_season_range_valid(self):
        for rec in data_source_inventory:
            first, last = rec.available_seasons
            assert first <= last, f"Invalid range: {rec.name}"
            assert first >= 1920, f"Implausible start: {rec.name}"

    def test_nflverse_present(self):
        names = {r.name.lower() for r in data_source_inventory}
        assert any("nflverse" in n or "nfl_data" in n for n in names)

    def test_free_sources_exist(self):
        assert any(r.is_free for r in data_source_inventory)


class TestGenerateInventoryReport:
    def test_returns_string(self):
        report = generate_inventory_report(data_source_inventory)
        assert isinstance(report, str)
        assert len(report) > 0

    def test_contains_source_names(self):
        report = generate_inventory_report(data_source_inventory)
        for rec in data_source_inventory[:3]:
            assert rec.name in report or rec.provider in report
