"""Tests for DuckDB schema creation and database operations."""

import polars as pl
import pytest

from nfl_intelligence.storage.database import NflDatabase


EXPECTED_CORE_TABLES = [
    "player_stat_predictions",
    "player_stat_distributions",
    "prediction_quantiles",
    "prediction_snapshots",
    "prediction_uncertainty",
    "player_predictability",
    "conditional_predictability",
    "prediction_error_history",
    "model_calibration",
    "market_providers",
    "market_events",
    "market_contracts",
    "market_outcomes",
    "market_player_mappings",
    "market_quotes",
    "market_price_history",
    "market_settlement_rules",
    "market_resolutions",
    "market_prediction_matches",
    "market_discrepancies",
    "paper_trading_signals",
    "paper_orders",
    "paper_fills",
    "paper_positions",
    "historical_market_backtests",
    "market_model_comparisons",
    "research_reports",
]


@pytest.fixture
def db():
    with NflDatabase.in_memory() as conn:
        yield conn


class TestNflDatabaseInMemory:
    def test_in_memory_creates_connection(self, db):
        result = db.query("SELECT 1 AS x")
        assert result["x"][0] == 1

    def test_execute_returns_result(self, db):
        db.execute("CREATE TABLE test_tbl (id INTEGER, val FLOAT)")
        db.execute("INSERT INTO test_tbl VALUES (1, 3.14)")
        result = db.query("SELECT * FROM test_tbl")
        assert len(result) == 1
        assert float(result["val"][0]) == pytest.approx(3.14)

    def test_query_returns_polars_dataframe(self, db):
        result = db.query("SELECT 42 AS answer")
        assert isinstance(result, pl.DataFrame)

    def test_create_schema_creates_table(self, db):
        ddl = "CREATE TABLE IF NOT EXISTS temp_tbl (a VARCHAR, b INTEGER)"
        db.create_schema(ddl)
        result = db.query("SHOW TABLES")
        tables = result.to_series(0).to_list()
        assert "temp_tbl" in tables

    def test_requires_connection(self):
        from nfl_intelligence.storage.database import DatabaseConnectionError
        db = NflDatabase(":memory:")
        with pytest.raises((RuntimeError, DatabaseConnectionError)):
            db.execute("SELECT 1")


class TestExtendedSchemaCreation:
    def test_extended_tables_created(self, db):
        from nfl_intelligence.storage.schemas_extended import create_extended_tables
        try:
            import duckdb
            raw = duckdb.connect(":memory:")
        except ImportError:
            pytest.skip("duckdb not available")
        create_extended_tables(raw)
        result = raw.execute("SHOW TABLES").fetchdf()
        tables = set(result.iloc[:, 0].tolist())
        for t in EXPECTED_CORE_TABLES:
            assert t in tables, f"Table '{t}' missing from extended schema"

    def test_extended_ddl_list_non_empty(self):
        from nfl_intelligence.storage.schemas_extended import extended_ddl
        assert len(extended_ddl) > 10

    def test_all_ddls_are_strings(self):
        from nfl_intelligence.storage.schemas_extended import extended_ddl
        for ddl in extended_ddl:
            assert isinstance(ddl, str)
            assert "CREATE TABLE" in ddl.upper()

    def test_prediction_snapshots_has_key_columns(self):
        from nfl_intelligence.storage.schemas_extended import prediction_snapshots_ddl
        # Use actual column names from the DDL
        for col in ("player_id", "season", "week", "stat_col", "prob_over"):
            assert col in prediction_snapshots_ddl

    def test_market_contracts_has_key_columns(self):
        from nfl_intelligence.storage.schemas_extended import market_contracts_ddl
        for col in ("contract_id", "provider_name", "title"):
            assert col in market_contracts_ddl

    def test_paper_trading_signals_has_key_columns(self):
        from nfl_intelligence.storage.schemas_extended import paper_trading_signals_ddl
        for col in ("signal_id", "disc", "signal_type"):
            assert col in paper_trading_signals_ddl
