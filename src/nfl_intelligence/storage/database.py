"""DuckDB-backed analytical database wrapper for NFL intelligence data."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import polars as pl


class DatabaseConnectionError(OSError):
    """Raised when a DuckDB connection cannot be established."""


class NflDatabase:
    """Context-managed DuckDB connection for the NFL intelligence data lake.

    Provides polars-native query results and parquet registration for
    the layered data lake (raw → standardized → canonical → features).

    Args:
        db_path: Path to the DuckDB database file. Use ':memory:' for
            ephemeral in-memory databases (testing).
        memory_limit: DuckDB memory limit string (e.g., '8GB', '4GB').
        read_only: Open database in read-only mode if True.
    """

    def __init__(
        self,
        db_path: Path | str,
        memory_limit: str = "8GB",
        read_only: bool = False,
    ) -> None:
        """Initialize without opening a connection (lazy connect on enter)."""
        self._db_path = Path(db_path) if db_path != ":memory:" else Path(":memory:")
        self._memory_limit = memory_limit
        self._read_only = read_only
        self._conn: Any = None  # duckdb.DuckDBPyConnection

    def _connect(self) -> None:
        """Open the underlying DuckDB connection and configure it.

        Raises:
            DatabaseConnectionError: If duckdb cannot open the database.
        """
        try:
            import duckdb

            path_str = str(self._db_path)
            self._conn = duckdb.connect(path_str, read_only=self._read_only)
            self._conn.execute(f"SET memory_limit='{self._memory_limit}'")
            self._conn.execute("INSTALL json; LOAD json;")
        except Exception as exc:
            raise DatabaseConnectionError(f"Cannot open DuckDB at {self._db_path}: {exc}") from exc

    def __enter__(self) -> NflDatabase:
        """Open connection on context entry.

        Returns:
            Self, with connection open.
        """
        self._connect()
        return self

    def __exit__(self, *_: object) -> None:
        """Close connection on context exit."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _require_connection(self) -> None:
        """Raise if the connection has not been opened yet.

        Raises:
            DatabaseConnectionError: If used outside a context manager.
        """
        if self._conn is None:
            raise DatabaseConnectionError(
                "NflDatabase must be used as a context manager (with NflDatabase(...) as db:)"
            )

    def execute(self, sql: str, params: list | None = None) -> Any:
        """Execute a SQL statement that does not return rows.

        Args:
            sql: SQL statement string.
            params: Optional positional parameters for parameterized queries.

        Returns:
            DuckDB relation result object (caller may ignore for DDL).
        """
        self._require_connection()
        if params:
            return self._conn.execute(sql, params)
        return self._conn.execute(sql)

    def query(self, sql: str, params: list | None = None) -> pl.DataFrame:
        """Execute a SELECT and return results as a Polars DataFrame.

        Args:
            sql: SELECT statement string.
            params: Optional positional parameters.

        Returns:
            Query result as a Polars DataFrame.
        """
        import polars as pl

        self._require_connection()
        if params:
            return pl.from_arrow(self._conn.execute(sql, params).to_arrow_table())
        return pl.from_arrow(self._conn.sql(sql).to_arrow_table())

    def register_parquet(self, table_name: str, path: Path) -> None:
        """Register a parquet file (or glob) as a virtual DuckDB table.

        Args:
            table_name: SQL table name to register under.
            path: Path to parquet file or glob pattern (e.g., 'data/**/*.parquet').
        """
        self._require_connection()
        self._conn.execute(
            f"CREATE OR REPLACE VIEW {table_name} AS SELECT * FROM read_parquet('{path}')"
        )

    def create_schema(self, schema_sql: str) -> None:
        """Execute a DDL string to create tables/views.

        Args:
            schema_sql: One or more SQL DDL statements separated by semicolons.
        """
        self._require_connection()
        for statement in schema_sql.split(";"):
            stmt = statement.strip()
            if stmt:
                self._conn.execute(stmt)

    @classmethod
    def in_memory(cls) -> NflDatabase:
        """Create an ephemeral in-memory database for testing.

        Returns:
            NflDatabase configured to use ':memory:' (no file created).
        """
        return cls(Path(":memory:"), memory_limit="2GB")
