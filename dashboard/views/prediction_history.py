"""Prediction History dashboard view.

Tracks all predictions made over time vs actual outcomes.
Answers: is model improving? when does it fail?

Shows:
  - Rolling MAE/skill_score over weeks
  - Prediction vs actual scatter by position
  - Worst misses table
  - Coverage of prediction intervals
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from style import inject_css


def _load_or_simulate(n: int = 300, seed: int = 7) -> pd.DataFrame:
    """Load prediction history parquet or return synthetic demo."""
    p = _repo_root / "data" / "processed" / "prediction_history.parquet"
    if p.exists():
        return pd.read_parquet(p)
    rng = np.random.default_rng(seed)
    true_val = rng.exponential(60, n)
    pred_val = np.clip(true_val + rng.normal(0, 15, n), 0, None)
    seasons = rng.choice([2021, 2022, 2023, 2024], n)
    weeks = rng.integers(1, 18, n)
    positions = rng.choice(["QB", "RB", "WR", "TE"], n, p=[0.1, 0.3, 0.4, 0.2])
    stat_cols = rng.choice(["passing_yards", "rushing_yards", "receiving_yards"], n)
    return pd.DataFrame({
        "season": seasons,
        "week": weeks,
        "position": positions,
        "stat_col": stat_cols,
        "player_name": [f"Player {rng.integers(0, 50)}" for _ in range(n)],
        "actual": true_val,
        "predicted": pred_val,
        "error": true_val - pred_val,
        "abs_error": np.abs(true_val - pred_val),
    })


def render() -> None:
    """Render prediction history page."""
    inject_css()
    st.title("📜 Prediction History")
    st.caption("Tracks model predictions vs actual outcomes over time.")

    df = _load_or_simulate()
    if not ((_repo_root / "data" / "processed" / "prediction_history.parquet").exists()):
        st.info("Showing synthetic demo data. Run pipeline to populate real predictions.", icon="📊")

    # ── Filters ─────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    seasons = sorted(df["season"].unique())
    sel_seasons = col1.multiselect("Season", seasons, default=seasons[-2:])
    positions = sorted(df["position"].unique())
    sel_pos = col2.multiselect("Position", positions, default=positions)
    stats = sorted(df["stat_col"].unique())
    sel_stat = col3.selectbox("Stat", stats)

    mask = (
        df["season"].isin(sel_seasons)
        & df["position"].isin(sel_pos)
        & (df["stat_col"] == sel_stat)
    )
    view = df[mask].copy()
    if view.empty:
        st.warning("No data for selected filters.")
        return

    # ── Summary metrics ──────────────────────────────────────────────
    mae = view["abs_error"].mean()
    rmse = float(np.sqrt((view["error"] ** 2).mean()))
    bias = view["error"].mean()
    n_preds = len(view)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("N Predictions", f"{n_preds:,}")
    c2.metric("MAE", f"{mae:.1f}")
    c3.metric("RMSE", f"{rmse:.1f}")
    c4.metric("Bias", f"{bias:+.1f}", help="Positive = model over-predicts")

    st.divider()

    # ── Rolling MAE by week ──────────────────────────────────────────
    st.subheader("Rolling MAE by Week")
    weekly = (
        view.groupby(["season", "week"])["abs_error"]
        .mean()
        .reset_index()
        .sort_values(["season", "week"])
    )
    weekly["label"] = weekly["season"].astype(str) + " W" + weekly["week"].astype(str)
    fig = px.line(
        weekly, x="label", y="abs_error", color="season",
        labels={"abs_error": "MAE", "label": "Week"},
        title=f"Weekly MAE — {sel_stat}",
    )
    fig.update_layout(plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e", font_color="#e0e0e0")
    st.plotly_chart(fig, use_container_width=True)

    # ── Actual vs predicted scatter ──────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Actual vs Predicted")
        fig2 = px.scatter(
            view.sample(min(400, len(view))),
            x="predicted", y="actual", color="position",
            opacity=0.5, trendline="ols",
            labels={"predicted": "Predicted", "actual": "Actual"},
        )
        fig2.add_shape(type="line",
                       x0=view["predicted"].min(), x1=view["predicted"].max(),
                       y0=view["predicted"].min(), y1=view["predicted"].max(),
                       line=dict(dash="dash", color="#FFD700"))
        fig2.update_layout(plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e", font_color="#e0e0e0")
        st.plotly_chart(fig2, use_container_width=True)

    with col_b:
        st.subheader("Error Distribution")
        fig3 = px.histogram(view, x="error", nbins=30, color="position",
                            labels={"error": "Prediction Error (actual - predicted)"},
                            barmode="overlay", opacity=0.7)
        fig3.add_vline(x=0, line_dash="dash", line_color="#FFD700")
        fig3.update_layout(plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e", font_color="#e0e0e0")
        st.plotly_chart(fig3, use_container_width=True)

    # ── Worst misses ─────────────────────────────────────────────────
    with st.expander("💥 Worst Misses"):
        worst = view.nlargest(20, "abs_error")[
            ["player_name", "season", "week", "actual", "predicted", "error"]
        ].reset_index(drop=True)
        worst["error"] = worst["error"].round(1)
        worst["actual"] = worst["actual"].round(1)
        worst["predicted"] = worst["predicted"].round(1)
        st.dataframe(worst, use_container_width=True)
