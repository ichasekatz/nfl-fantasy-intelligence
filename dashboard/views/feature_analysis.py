"""Feature importance and correlation analysis view."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl

from style import style_dataframe


@st.cache_data(ttl=3600, show_spinner=False)
def _train_lgbm(position: str, train_seasons: list[int]) -> tuple[list[str], list[float]] | None:
    """Train LightGBM and return feature importances.

    Args:
        position (str): QB/RB/WR/TE.
        train_seasons (list[int]): Seasons to use for training.

    Returns:
        Tuple of (feature_names, importances), or None on failure.
    """
    from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer
    from nfl_intelligence.feature_store.temporal_features import TemporalFeatureEngine
    from nfl_intelligence.forecasting.lgbm_model import LightGBMForecaster

    data_root = _repo_root / "data"
    ingester = NflverseIngester(data_root=data_root)
    standardizer = NflverseStandardizer()
    raw = ingester.fetch_weekly_stats(train_seasons)
    std = standardizer.standardize_weekly_stats(raw)
    pos_stats = std.filter(pl.col("position") == position)
    if len(pos_stats) < 50:
        return None
    engine = TemporalFeatureEngine(pos_stats)
    df = engine.build_training_dataset()

    feature_cols = [
        c for c in df.columns
        if any(s in c for s in ["_L1_mean", "_L3_mean", "_L5_mean", "_ewm_recent_mean"])
    ]
    target = "fantasy_points_hppr"
    X = df.select(feature_cols).fill_nan(0.0).fill_null(0.0).to_numpy()
    y = df[target].fill_nan(0.0).fill_null(0.0).to_numpy()

    model = LightGBMForecaster(n_estimators=200, learning_rate=0.05, random_state=42, fit_quantile_models=False)
    model.fit(X, y, feature_names=feature_cols)

    importances = model.feature_importances
    if not importances:
        return None
    names = list(importances.keys())
    vals = list(importances.values())
    return names, vals


def render() -> None:
    """Render feature importance and correlation analysis."""
    st.title("🔬 Feature Analysis")
    st.caption("Feature importances from LightGBM trained on historical seasons.")

    positions = st.session_state.get("sel_positions", ["WR"])
    seasons = st.session_state.get("sel_seasons", (2016, 2023))

    col1, col2 = st.columns([1, 3])
    with col1:
        sel_pos = st.selectbox("Position", positions or ["WR", "QB", "RB", "TE"])
        train_end = st.selectbox("Train through season", list(range(seasons[0] + 2, seasons[1])), index=0)
        train_seasons_list = list(range(seasons[0], train_end + 1))
        top_n = st.slider("Top N features", 10, 40, 20)

    with col2:
        with st.spinner(f"Training LightGBM on {sel_pos} {seasons[0]}–{train_end}..."):
            result = _train_lgbm(sel_pos, train_seasons_list)

        if result is None:
            st.warning("Not enough data to train. Try a wider season range.")
            return

        names, vals = result
        imp_df = pl.DataFrame({"feature": names, "importance": vals}).sort("importance", descending=True).head(top_n)

        fig = px.bar(
            imp_df.to_pandas(),
            x="importance",
            y="feature",
            orientation="h",
            title=f"{sel_pos} Top {top_n} Feature Importances (LightGBM gain)",
            color="importance",
            color_continuous_scale="YlOrRd",
        )
        fig.update_layout(
            height=600,
            yaxis={"autorange": "reversed"},
            plot_bgcolor="#1A1F2E",
            paper_bgcolor="#0D1117",
            font_color="#E8EAF0",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Feature Importance Table")
        styled = style_dataframe(imp_df.to_pandas(), higher_is_better=["importance"])
        st.dataframe(styled, use_container_width=True, hide_index=True)
