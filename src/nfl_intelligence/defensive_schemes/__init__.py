"""Defensive matchup and scheme feature engineering."""

from nfl_intelligence.defensive_schemes.features import (
    CoverageTendency,
    DefensiveSchemeEngine,
    classify_coverage_tendency,
)

__all__ = ["CoverageTendency", "DefensiveSchemeEngine", "classify_coverage_tendency"]
