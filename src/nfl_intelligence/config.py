"""Application settings loaded from environment variables and .env files.

Uses pydantic-settings for typed, validated configuration. Call get_settings()
anywhere in the codebase; the result is cached after the first call.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class NflIntelligenceSettings(BaseSettings):
    """All configuration for the NFL Intelligence Engine.

    Values are resolved in this order (highest priority first):
    1. Environment variables
    2. .env file in the working directory
    3. Defaults defined here

    Args:
        data_root (Path): Root directory for all data layers.
        nfl_data_py_cache (Path): Cache directory for nfl_data_py downloads.
        mlflow_tracking_uri (str): URI for the MLflow tracking server.
        mlflow_experiment_name (str): Default MLflow experiment name.
        api_host (str): Host for the FastAPI prediction server.
        api_port (int): Port for the FastAPI prediction server.
        api_secret_key (str): Secret key for API authentication.
        log_level (str): Minimum log level (DEBUG/INFO/WARNING/ERROR).
        n_jobs (int): Number of parallel workers for CPU-bound tasks.
        duckdb_memory_limit (str): DuckDB memory cap (e.g. "8GB").
        pff_data_dir (Path | None): Directory containing PFF CSV exports. None
            if the user has no PFF subscription.
        ngs_api_key (str | None): NFL Next Gen Stats API key. None if unavailable.
        odds_api_key (str | None): The-Odds-API key. None if unavailable.
        noaa_api_token (str | None): NOAA Climate Data Online token. None if
            unavailable.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Storage ───────────────────────────────────────────────────────────────
    data_root: Path = Field(default=Path("./data"), description="Root data directory")
    nfl_data_py_cache: Path = Field(
        default=Path("./data/raw/nfl_data_py_cache"),
        description="Cache dir for nfl_data_py",
    )

    # ── Experiment tracking ───────────────────────────────────────────────────
    mlflow_tracking_uri: str = Field(default="./mlruns")
    mlflow_experiment_name: str = Field(default="nfl-intelligence")

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_secret_key: str = Field(default="change-me-in-production")

    # ── Logging ───────────────────────────────────────────────────────────────
    log_level: str = Field(default="INFO")

    # ── Compute ───────────────────────────────────────────────────────────────
    n_jobs: int = Field(default=4, ge=1)
    duckdb_memory_limit: str = Field(default="8GB")

    # ── Optional commercial / gated data ─────────────────────────────────────
    pff_data_dir: Path | None = Field(default=None)
    ngs_api_key: str | None = Field(default=None)
    odds_api_key: str | None = Field(default=None)
    noaa_api_token: str | None = Field(default=None)

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        """Ensure log level is one of the standard loguru levels.

        Args:
            v (str): Raw log level string from environment.

        Returns:
            Uppercased, validated log level string.

        Raises:
            ValueError: If the value is not a recognised loguru level.
        """
        valid = {"TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level must be one of {valid}, got {v!r}")
        return upper

    # ── Derived paths ─────────────────────────────────────────────────────────
    @property
    def raw_data_path(self) -> Path:
        """Absolute path to the raw data layer.

        Returns:
            Path: data_root / "raw"
        """
        return self.data_root / "raw"

    @property
    def standardized_data_path(self) -> Path:
        """Absolute path to the standardized data layer.

        Returns:
            Path: data_root / "standardized"
        """
        return self.data_root / "standardized"

    @property
    def processed_data_path(self) -> Path:
        """Absolute path to the processed data layer.

        Returns:
            Path: data_root / "processed"
        """
        return self.data_root / "processed"

    @property
    def features_path(self) -> Path:
        """Absolute path to the temporal feature store.

        Returns:
            Path: data_root / "features"
        """
        return self.data_root / "features"

    @property
    def predictions_path(self) -> Path:
        """Absolute path to prediction snapshot storage.

        Returns:
            Path: data_root / "predictions"
        """
        return self.data_root / "predictions"

    @property
    def has_pff(self) -> bool:
        """Whether PFF data directory is configured and exists on disk.

        Returns:
            bool: True only if pff_data_dir is set and the directory exists.
        """
        return self.pff_data_dir is not None and self.pff_data_dir.exists()

    @property
    def has_ngs(self) -> bool:
        """Whether an NFL Next Gen Stats API key is configured.

        Returns:
            bool: True if ngs_api_key is a non-empty string.
        """
        return bool(self.ngs_api_key)

    @property
    def has_odds(self) -> bool:
        """Whether a betting-market API key is configured.

        Returns:
            bool: True if odds_api_key is a non-empty string.
        """
        return bool(self.odds_api_key)

    @property
    def has_noaa(self) -> bool:
        """Whether a NOAA Climate Data Online token is configured.

        Returns:
            bool: True if noaa_api_token is a non-empty string.
        """
        return bool(self.noaa_api_token)


@lru_cache(maxsize=1)
def get_settings() -> NflIntelligenceSettings:
    """Return the cached application settings singleton.

    Reads from environment / .env on first call; subsequent calls return
    the same object without re-parsing.

    Returns:
        NflIntelligenceSettings: The loaded and validated settings object.
    """
    return NflIntelligenceSettings()
