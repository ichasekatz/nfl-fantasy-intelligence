"""Player projection rankings using EWM model on latest available data."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl

from style import style_dataframe


@st.cache_data(ttl=3600)
def _load_features(position: str, season: int) -> pl.DataFrame:
    """Load weekly stats and build temporal features for one position/season.

    Args:
        position (str): QB/RB/WR/TE.
        season (int): NFL season year.

    Returns:
        Feature DataFrame, or empty if data unavailable.
    """
    from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer
    from nfl_intelligence.feature_store.temporal_features import TemporalFeatureEngine

    data_root = _repo_root / "data"
    ingester = NflverseIngester(data_root=data_root)
    standardizer = NflverseStandardizer()
    raw = ingester.fetch_weekly_stats([season])
    std = standardizer.standardize_weekly_stats(raw)
    pos_stats = std.filter(pl.col("position") == position)
    if len(pos_stats) == 0:
        return pl.DataFrame()
    engine = TemporalFeatureEngine(pos_stats)
    return engine.build_training_dataset()


def render() -> None:
    """Render the player projections rankings page."""
    st.title("🏈 Player Projections")
    st.caption("Rankings based on EWM projection using most recent available data. No future information used.")

    positions = st.session_state.get("sel_positions", ["WR"])
    seasons = st.session_state.get("sel_seasons", (2016, 2023))

    col1, col2 = st.columns([1, 3])
    with col1:
        sel_pos = st.selectbox("Position", positions or ["WR", "QB", "RB", "TE"])
        sel_season = st.selectbox("Season", list(range(seasons[1], seasons[0] - 1, -1)))
        min_pts = st.slider("Min fantasy pts (actual)", 0, 20, 2, help="Filter out low-usage players")

    with st.spinner(f"Loading {sel_pos} {sel_season} features..."):
        try:
            df = _load_features(sel_pos, sel_season)
        except Exception as exc:
            st.error(f"Failed to load data: {exc}")
            return

    if len(df) == 0:
        st.warning(f"No data for {sel_pos} {sel_season}.")
        return

    ewm_col = "fantasy_points_hppr_ewm_recent_mean"
    if ewm_col not in df.columns:
        st.warning("EWM feature column not found. Run pipeline first.")
        return

    # Most recent week per player
    latest = (
        df.sort(["gsis_id", "week"], descending=[False, True])
        .group_by("gsis_id")
        .first()
        .filter(pl.col("fantasy_points_hppr") >= min_pts)
        .sort(ewm_col, descending=True)
    )

    name_col = "player_display_name" if "player_display_name" in latest.columns else "player_name"
    show_cols = [c for c in [name_col, "team", "week", "fantasy_points_hppr", ewm_col,
                              "target_share_L3_mean", "recv_air_yards_L3_mean"] if c in latest.columns]

    with col2:
        st.subheader(f"{sel_pos} EWM Rankings — Season {sel_season}")
        styled = style_dataframe(
            latest.select(show_cols).to_pandas().reset_index(drop=True),
            higher_is_better=[ewm_col, "fantasy_points_hppr", "target_share_L3_mean"],
            lower_is_better=[],
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)
