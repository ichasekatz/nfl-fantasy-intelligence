"""Prediction calibration analysis: reliability diagrams and error distributions."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl
import numpy as np

from style import style_dataframe


@st.cache_data(ttl=3600, show_spinner=False)
def _build_predictions(position: str, train_seasons: tuple[int, ...], test_season: int) -> pl.DataFrame | None:
    """Build EWM and LightGBM predictions for a test season.

    Args:
        position (str): QB/RB/WR/TE.
        train_seasons (tuple[int, ...]): Seasons for training.
        test_season (int): Season to predict.

    Returns:
        DataFrame with actual, ewm_pred, lgbm_pred columns.
    """
    from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer
    from nfl_intelligence.feature_store.temporal_features import TemporalFeatureEngine
    from nfl_intelligence.forecasting import ExponentiallyWeightedBaseline
    from nfl_intelligence.forecasting.lgbm_model import LightGBMForecaster

    data_root = _repo_root / "data"
    ingester = NflverseIngester(data_root=data_root)
    std = NflverseStandardizer()

    all_seasons = list(train_seasons) + [test_season]
    raw = ingester.fetch_weekly_stats(all_seasons)
    df_std = std.standardize_weekly_stats(raw)
    pos_df = df_std.filter(pl.col("position") == position)

    engine = TemporalFeatureEngine(pos_df)
    df = engine.build_training_dataset()

    feature_cols = [
        c for c in df.columns
        if any(s in c for s in ["_L1_mean", "_L3_mean", "_L5_mean", "_ewm_recent_mean"])
    ]
    target = "fantasy_points_hppr"

    train = df.filter(pl.col("season").is_in(list(train_seasons)))
    test = df.filter(pl.col("season") == test_season)
    if len(train) < 50 or len(test) == 0:
        return None

    X_train = train.select(feature_cols).fill_nan(0.0).fill_null(0.0).to_numpy()
    y_train = train[target].fill_nan(0.0).fill_null(0.0).to_numpy()
    X_test = test.select(feature_cols).fill_nan(0.0).fill_null(0.0).to_numpy()
    y_test = test[target].fill_nan(0.0).fill_null(0.0).to_numpy()

    col_index = {col: i for i, col in enumerate(feature_cols)}
    ewm_col = f"{target}_ewm_recent_mean"
    ewm_model = ExponentiallyWeightedBaseline(ewm_col_idx=col_index.get(ewm_col, 0))
    ewm_model.fit(X_train, y_train)
    ewm_preds = ewm_model.predict(X_test)

    lgbm = LightGBMForecaster(n_estimators=200, random_state=42, fit_quantile_models=False)
    lgbm.fit(X_train, y_train)
    lgbm_preds = lgbm.predict(X_test)

    name_col = "player_display_name" if "player_display_name" in test.columns else "player_name"
    return pl.DataFrame({
        "player": test[name_col].to_list(),
        "week": test["week"].to_list(),
        "actual": y_test.tolist(),
        "ewm_pred": ewm_preds.tolist(),
        "lgbm_pred": lgbm_preds.tolist(),
    })


def render() -> None:
    """Render calibration diagnostics page."""
    st.title("📐 Calibration")
    st.caption("Error distribution, residual analysis, and prediction vs actual scatter.")

    seasons = st.session_state.get("sel_seasons", (2016, 2023))
    positions = st.session_state.get("sel_positions", ["WR"])

    col1, col2 = st.columns([1, 3])
    with col1:
        sel_pos = st.selectbox("Position", positions or ["WR", "QB", "RB", "TE"])
        test_season = st.selectbox("Test season", list(range(seasons[0] + 3, seasons[1] + 1)), index=0)
        train_seasons = tuple(range(seasons[0], test_season))

    with st.spinner("Building predictions..."):
        preds = _build_predictions(sel_pos, train_seasons, test_season)

    if preds is None:
        st.warning("Not enough data. Try a wider season range.")
        return

    with col2:
        tabs = st.tabs(["Scatter", "Error Distribution", "Residuals by Week"])

        with tabs[0]:
            for model_col, model_name in [("ewm_pred", "EWM"), ("lgbm_pred", "LightGBM")]:
                fig = px.scatter(
                    preds.to_pandas(),
                    x=model_col,
                    y="actual",
                    opacity=0.5,
                    title=f"{sel_pos} {model_name}: Predicted vs Actual ({test_season})",
                    labels={model_col: "Predicted", "actual": "Actual"},
                    trendline="ols",
                )
                max_val = max(preds["actual"].max(), preds[model_col].max()) or 50
                fig.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                              line=dict(color="#FF6B35", dash="dot"))
                fig.update_layout(plot_bgcolor="#1A1F2E", paper_bgcolor="#0D1117", font_color="#E8EAF0")
                st.plotly_chart(fig, use_container_width=True)

        with tabs[1]:
            preds_pd = preds.to_pandas()
            preds_pd["ewm_error"] = preds_pd["actual"] - preds_pd["ewm_pred"]
            preds_pd["lgbm_error"] = preds_pd["actual"] - preds_pd["lgbm_pred"]
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(x=preds_pd["ewm_error"], name="EWM", opacity=0.7, marker_color="#FF6B35", nbinsx=30))
            fig2.add_trace(go.Histogram(x=preds_pd["lgbm_error"], name="LightGBM", opacity=0.7, marker_color="#4ECDC4", nbinsx=30))
            fig2.update_layout(
                title=f"{sel_pos} Prediction Errors (actual − predicted)",
                barmode="overlay",
                plot_bgcolor="#1A1F2E", paper_bgcolor="#0D1117", font_color="#E8EAF0",
            )
            st.plotly_chart(fig2, use_container_width=True)

        with tabs[2]:
            preds_pd = preds.to_pandas()
            preds_pd["ewm_error"] = preds_pd["actual"] - preds_pd["ewm_pred"]
            weekly_err = preds_pd.groupby("week")["ewm_error"].agg(["mean", "std"]).reset_index()
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=weekly_err["week"], y=weekly_err["mean"], mode="lines+markers",
                                      name="Mean error", line_color="#FF6B35"))
            fig3.add_trace(go.Bar(x=weekly_err["week"], y=weekly_err["std"],
                                  name="Std dev", marker_color="#4ECDC4", opacity=0.4))
            fig3.update_layout(
                title=f"{sel_pos} EWM Error by Week (test season {test_season})",
                plot_bgcolor="#1A1F2E", paper_bgcolor="#0D1117", font_color="#E8EAF0",
            )
            st.plotly_chart(fig3, use_container_width=True)
