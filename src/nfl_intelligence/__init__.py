"""NFL Fantasy Intelligence Engine.

A research-grade, multi-model system for forecasting NFL player performance
and fantasy football outcomes. Covers individual player skill, defensive
matchups, offensive/defensive schemes, coaching tendencies, player usage,
injuries, weather, and game context.

Modules:
    ingestion: Raw data ingestion from public and optional commercial sources.
    identity: Cross-provider player/team/game entity resolution.
    storage: Layered data lake (raw → standardized → canonical → features).
    validation: Data quality checks and leakage tests.
    feature_store: Point-in-time correct temporal feature computation.
    player_models: Position-specific performance models (QB/RB/WR/TE/K/DST).
    team_models: Team environment, pace, and game-script models.
    coaching: Offensive and defensive coordinator tendency models.
    defensive_schemes: Coverage type identification and historical tendencies.
    coverage: Individual defender assignment and coverage matchup models.
    blocking: Offensive line evaluation and RB/QB impact models.
    injuries: Availability probability and workload prediction.
    weather: Stadium environment and weather effect models.
    matchups: Player-versus-defense interaction models.
    opportunity: Snap, route, carry, and target share forecasting.
    forecasting: Multi-horizon prediction pipeline and ensembles.
    evaluation: Walk-forward backtesting and calibration metrics.
    fantasy_scoring: Flexible scoring rules engine.
    explainability: SHAP, feature importance, and local explanations.
    api: FastAPI prediction service.
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Chase Katz"
