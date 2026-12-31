"""Era-specific model configuration for NFL historical data.

NFL data availability differs substantially by season:
  - Model A (1999-2008): Basic stats only — rushing/receiving/passing yards, TDs
  - Model B (2009-2015): Play-by-play level stats added
  - Model C (2016-2018): Air yards, target share, snap counts added
  - Model D (2019+): Next Gen Stats added (avg separation, cushion, etc.)
  - Model E (adaptive): Automatically selects best config for available columns

Feature sets and model hyperparameters are adjusted per era so models
are only trained on consistently-available columns (no silent NaN fill).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EraConfig:
    """Model configuration for a specific NFL data era.

    Args:
        name (str): Config label (e.g. 'model_a').
        seasons (tuple[int, int]): Inclusive season range (start, end).
        feature_cols (list[str]): Columns to use as features.
        target_cols (list[str]): Stats to model.
        lgbm_params (dict): LightGBM hyperparameter overrides for this era.
        notes (str): Human-readable description.
    """

    name: str
    seasons: tuple[int, int]
    feature_cols: list[str] = field(default_factory=list)
    target_cols: list[str] = field(default_factory=list)
    lgbm_params: dict = field(default_factory=dict)
    notes: str = ""

    def covers(self, season: int) -> bool:
        """Return True if season falls within this era."""
        return self.seasons[0] <= season <= self.seasons[1]


# ── Era definitions ───────────────────────────────────────────────────────────

_BASE_FEATURES = [
    "season", "week",
    "ewm_rushing_yards", "ewm_receiving_yards", "ewm_passing_yards",
    "ewm_fantasy_points_hppr",
    "l3_rushing_yards", "l3_receiving_yards", "l3_passing_yards",
    "l3_fantasy_points_hppr",
]

_PBP_FEATURES = [
    "targets", "carries", "air_yards",
    "ewm_targets", "ewm_carries",
    "l3_targets", "l3_carries",
]

_CHARTING_FEATURES = [
    "target_share", "air_yards_share", "snap_pct", "route_participation",
    "ewm_target_share", "ewm_snap_pct",
    "target_share_trend_delta", "snap_pct_trend_delta",
]

_NGS_FEATURES = [
    "avg_time_to_throw", "avg_air_yards_differential",
    "avg_intended_air_yards", "avg_completed_air_yards",
]

_SCHEME_FEATURES = [
    "dvp_rushing_yards_roll3", "dvp_receiving_yards_roll3",
    "dvp_passing_yards_roll3",
    "pass_defense_tendency_roll3",
]

_INJURY_FEATURES = [
    "injury_status_rank", "games_missed_streak", "returning_from_miss",
]

_DEFAULT_LGBM = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
)

MODEL_A = EraConfig(
    name="model_a",
    seasons=(1999, 2008),
    feature_cols=_BASE_FEATURES + _INJURY_FEATURES,
    target_cols=["rushing_yards", "receiving_yards", "passing_yards", "fantasy_points_hppr"],
    lgbm_params={**_DEFAULT_LGBM, "n_estimators": 200, "min_child_samples": 30},
    notes="Basic era: only box-score stats available. Conservative regularization due to small feature set.",
)

MODEL_B = EraConfig(
    name="model_b",
    seasons=(2009, 2015),
    feature_cols=_BASE_FEATURES + _PBP_FEATURES + _SCHEME_FEATURES + _INJURY_FEATURES,
    target_cols=["rushing_yards", "receiving_yards", "passing_yards",
                 "targets", "receptions", "fantasy_points_hppr"],
    lgbm_params={**_DEFAULT_LGBM, "n_estimators": 300},
    notes="PBP era: target/carry/air yards available. Scheme features from DvP.",
)

MODEL_C = EraConfig(
    name="model_c",
    seasons=(2016, 2018),
    feature_cols=_BASE_FEATURES + _PBP_FEATURES + _CHARTING_FEATURES + _SCHEME_FEATURES + _INJURY_FEATURES,
    target_cols=["rushing_yards", "receiving_yards", "passing_yards",
                 "targets", "receptions", "target_share", "fantasy_points_hppr"],
    lgbm_params={**_DEFAULT_LGBM, "n_estimators": 400},
    notes="Charting era: target share, snap pct, route participation available.",
)

MODEL_D = EraConfig(
    name="model_d",
    seasons=(2019, 2030),
    feature_cols=(_BASE_FEATURES + _PBP_FEATURES + _CHARTING_FEATURES
                  + _NGS_FEATURES + _SCHEME_FEATURES + _INJURY_FEATURES),
    target_cols=["rushing_yards", "receiving_yards", "passing_yards",
                 "targets", "receptions", "target_share", "snap_pct", "fantasy_points_hppr"],
    lgbm_params={**_DEFAULT_LGBM, "n_estimators": 500, "num_leaves": 63},
    notes="NGS era: separation, cushion, intended air yards. Full feature set.",
)

ALL_ERA_CONFIGS: list[EraConfig] = [MODEL_A, MODEL_B, MODEL_C, MODEL_D]


def get_era_config(season: int) -> EraConfig:
    """Return the appropriate era config for a given season.

    Args:
        season (int): NFL season year.

    Returns:
        EraConfig — falls back to MODEL_D (most permissive) if no match.
    """
    for cfg in ALL_ERA_CONFIGS:
        if cfg.covers(season):
            return cfg
    return MODEL_D


def available_features(season: int, available_cols: list[str]) -> list[str]:
    """Filter era feature list to only columns actually present.

    Args:
        season (int): NFL season year.
        available_cols (list[str]): Columns present in the dataset.

    Returns:
        Intersection of era feature list and available_cols.
    """
    cfg = get_era_config(season)
    return [c for c in cfg.feature_cols if c in available_cols]
