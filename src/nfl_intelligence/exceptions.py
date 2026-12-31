"""Custom exception hierarchy for the NFL Intelligence Engine.

All project-specific errors subclass NflIntelligenceError so callers
can catch the entire family with a single except clause, or narrow to
a specific failure type as needed.
"""

from __future__ import annotations


class NflIntelligenceError(Exception):
    """Base exception for all NFL Intelligence Engine errors."""


class DataSourceUnavailableError(NflIntelligenceError):
    """Raised when a data provider cannot be reached or returns no data."""


class DataLeakageError(NflIntelligenceError):
    """Raised when a point-in-time violation is detected in feature construction.

    This is a mandatory guard: any feature whose availability timestamp post-dates
    the prediction timestamp must raise this error rather than silently leak.
    """


class EntityResolutionError(NflIntelligenceError, KeyError):
    """Raised when a player, team, or game ID cannot be resolved across providers."""


class IngestionError(NflIntelligenceError):
    """Raised when raw data download or parsing fails."""


class FeatureComputationError(NflIntelligenceError):
    """Raised when the feature store fails to compute or retrieve a feature."""


class ModelNotFoundError(NflIntelligenceError, FileNotFoundError):
    """Raised when a saved model artifact cannot be located on disk."""


class ScoringConfigError(NflIntelligenceError, ValueError):
    """Raised when a fantasy scoring configuration is invalid or incomplete."""
