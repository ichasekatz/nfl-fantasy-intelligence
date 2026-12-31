"""Tests for extended database schema DDL (roadmap section 20)."""

import duckdb
import pytest

from nfl_intelligence.storage.schemas import all_ddl
from nfl_intelligence.storage.schemas_extended import (
    create_extended_tables,
    extended_ddl,
)


EXPECTED_TABLES = [
    # Prediction
    "player_stat_predictions",
    "player_stat_distributions",
    "prediction_quantiles",
    "prediction_snapshots",
    "prediction_uncertainty",
    "player_predictability",
    "conditional_predictability",
    "prediction_error_history",
    "model_calibration",
    # Market data
    "market_providers",
    "market_events",
    "market_contracts",
    "market_outcomes",
    "market_player_mappings",
    "market_quotes",
    "market_orderbook_snapshots",
    "market_price_history",
    "market_settlement_rules",
    "market_resolutions",
    "market_prediction_matches",
    "market_discrepancies",
    # Paper trading
    "paper_trading_signals",
    "paper_orders",
    "paper_fills",
    "paper_positions",
    # Research
    "historical_market_backtests",
    "market_model_comparisons",
    "research_reports",
]


@pytest.fixture
def conn():
    """In-memory DuckDB with core + extended tables."""
    c = duckdb.connect(":memory:")
    for ddl in all_ddl:
        c.execute(ddl)
    create_extended_tables(c)
    yield c
    c.close()


def _list_tables(c) -> set[str]:
    return {row[0] for row in c.execute("SHOW TABLES").fetchall()}


class TestExtendedDDL:
    def test_all_expected_tables_exist(self, conn):
        tables = _list_tables(conn)
        for t in EXPECTED_TABLES:
            assert t in tables, f"Missing table: {t}"

    def test_extended_ddl_count(self):
        assert len(extended_ddl) == len(EXPECTED_TABLES)

    def test_idempotent_create(self, conn):
        # Running again should not raise (IF NOT EXISTS guards)
        create_extended_tables(conn)
        assert len(_list_tables(conn)) >= len(EXPECTED_TABLES)


class TestPredictionTables:
    def test_insert_player_stat_prediction(self, conn):
        conn.execute("""
            INSERT INTO player_stat_predictions VALUES (
                'pred001', 'player001', 2024, 5, 'ridge', 'v1',
                'receiving_yards', 72.5, 18.3,
                TIMESTAMP '2024-11-01 12:00:00',
                TIMESTAMP '2024-11-01 10:00:00'
            )
        """)
        rows = conn.execute("SELECT * FROM player_stat_predictions").fetchall()
        assert len(rows) == 1

    def test_insert_prediction_snapshot(self, conn):
        conn.execute("""
            INSERT INTO prediction_snapshots VALUES (
                'snap001', 'player001', 'receiving_yards', 2024, 5,
                TIMESTAMP '2024-11-01 10:00:00',
                72.5, 18.3, 70.0, 0.52, 68.0
            )
        """)
        rows = conn.execute("SELECT * FROM prediction_snapshots").fetchall()
        assert len(rows) == 1

    def test_insert_model_calibration(self, conn):
        conn.execute("""
            INSERT INTO model_calibration VALUES (
                'cal001', 'ridge', 'receiving_yards', 'WR',
                0.10, 0.90, 0.88, 12.5, -0.02, 450,
                TIMESTAMP '2024-12-01 00:00:00'
            )
        """)
        result = conn.execute("SELECT empirical_coverage FROM model_calibration WHERE calibration_id='cal001'").fetchone()
        assert result[0] == pytest.approx(0.88)


class TestMarketTables:
    def test_insert_market_provider(self, conn):
        conn.execute("""
            INSERT INTO market_providers VALUES (
                'kalshi', 'Kalshi', 'https://trading.kalshi.com',
                0.07, 1.0, 'USD', TRUE, 'CFTC-regulated'
            )
        """)
        rows = conn.execute("SELECT * FROM market_providers").fetchall()
        assert len(rows) == 1

    def test_insert_market_contract(self, conn):
        conn.execute("""
            INSERT INTO market_contracts VALUES (
                'ctr001', 'kalshi', NULL,
                'Jefferson rec yds over 74.5', 'Justin Jefferson',
                'rec yds', 74.5, 'over', 'open',
                1200.0, NULL,
                TIMESTAMP '2024-11-01 09:00:00', NULL
            )
        """)
        rows = conn.execute("SELECT * FROM market_contracts WHERE contract_id='ctr001'").fetchall()
        assert len(rows) == 1

    def test_insert_market_discrepancy(self, conn):
        conn.execute("""
            INSERT INTO market_discrepancies VALUES (
                'disc001', 'ctr001', 'kalshi',
                0.65, 0.05, 0.55, 0.07,
                0.10, 0.07, 0.09, 0.02, TRUE,
                TIMESTAMP '2024-11-01 10:00:00'
            )
        """)
        rows = conn.execute("SELECT is_research_signal FROM market_discrepancies").fetchall()
        assert rows[0][0] is True


class TestPaperTradingTables:
    def test_insert_paper_order(self, conn):
        conn.execute("""
            INSERT INTO paper_orders VALUES (
                'ord001', NULL, 'ctr001', 'kalshi',
                'yes', 'buy', 10, 0.55, 'simulated',
                TIMESTAMP '2024-11-01 10:05:00'
            )
        """)
        rows = conn.execute("SELECT * FROM paper_orders").fetchall()
        assert len(rows) == 1

    def test_insert_paper_fill(self, conn):
        conn.execute("""
            INSERT INTO paper_orders VALUES (
                'ord002', NULL, 'ctr002', 'kalshi',
                'yes', 'buy', 5, 0.50, 'simulated',
                TIMESTAMP '2024-11-01 10:00:00'
            )
        """)
        conn.execute("""
            INSERT INTO paper_fills VALUES (
                'fill001', 'ord002', 0.51, 5, 0.035,
                TIMESTAMP '2024-11-01 10:00:01'
            )
        """)
        rows = conn.execute("SELECT fill_price FROM paper_fills").fetchall()
        assert rows[0][0] == pytest.approx(0.51)
