"""Tests for NflDatabase DuckDB wrapper."""

import pytest

from nfl_intelligence.storage.database import DatabaseConnectionError, NflDatabase


class TestNflDatabase:
    def test_in_memory_context_manager(self):
        with NflDatabase.in_memory() as db:
            assert db._conn is not None

    def test_connection_closes_on_exit(self):
        with NflDatabase.in_memory() as db:
            conn = db._conn
        assert db._conn is None

    def test_execute_ddl(self):
        with NflDatabase.in_memory() as db:
            db.execute("CREATE TABLE t (x INTEGER)")
            db.execute("INSERT INTO t VALUES (42)")
            result = db.query("SELECT x FROM t")
            assert result["x"][0] == 42

    def test_query_returns_polars_df(self):
        import polars as pl
        with NflDatabase.in_memory() as db:
            df = db.query("SELECT 1 AS a, 2 AS b")
            assert isinstance(df, pl.DataFrame)
            assert df["a"][0] == 1

    def test_query_with_params(self):
        with NflDatabase.in_memory() as db:
            db.execute("CREATE TABLE nums (n INTEGER)")
            db.execute("INSERT INTO nums VALUES (10), (20), (30)")
            result = db.query("SELECT n FROM nums WHERE n > ?", [15])
            assert set(result["n"].to_list()) == {20, 30}

    def test_create_schema(self):
        schema = """
        CREATE TABLE players (gsis_id TEXT PRIMARY KEY, name TEXT);
        CREATE TABLE games (game_id TEXT PRIMARY KEY, season INTEGER)
        """
        with NflDatabase.in_memory() as db:
            db.create_schema(schema)
            db.execute("INSERT INTO players VALUES ('001', 'Patrick Mahomes')")
            result = db.query("SELECT name FROM players")
            assert result["name"][0] == "Patrick Mahomes"

    def test_require_connection_outside_context(self):
        db = NflDatabase.in_memory()
        with pytest.raises(DatabaseConnectionError, match="context manager"):
            db.execute("SELECT 1")

    def test_multiple_entries(self):
        with NflDatabase.in_memory() as db:
            db.execute("CREATE TABLE t (v INTEGER)")
            db.execute("INSERT INTO t VALUES (1), (2), (3)")
            result = db.query("SELECT SUM(v) AS total FROM t")
            assert result["total"][0] == 6
