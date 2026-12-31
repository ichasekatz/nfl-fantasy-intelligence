"""Walk-forward backtesting results explorer."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl

from style import style_dataframe

_reports = _repo_root / "reports" / "generated"


def render() -> None:
    """Render backtesting results explorer."""
    st.title("🔄 Backtesting")
    st.caption("Walk-forward temporal cross-validation. Train on past seasons, test on held-out future season.")

    full_path = _reports / "full_pipeline_results.csv"
    if not full_path.exists():
        st.warning("No results found. Run `scripts/run_full_pipeline.py` first.")
        return

    df = pl.read_csv(str(full_path))

    # ── metrics explainer ────────────────────────────────────────────
    with st.expander("📖 Metric Definitions"):
        st.markdown("""
        | Metric | Description | Good = |
        |---|---|---|
        | **MAE** | Mean absolute error in fantasy points | Lower |
        | **RMSE** | Root mean squared error (punishes outliers more) | Lower |
        | **MBE** | Mean bias error (systematic over/under prediction) | Near 0 |
        | **Spearman ρ** | Rank correlation between predicted and actual rankings | Higher |
        | **Pairwise accuracy** | % of player pairs correctly ordered by prediction | Higher |
        | **Top-N accuracy** | % overlap between predicted top-N and actual top-N | Higher |
        """)

    positions = df["position"].unique().to_list() if "position" in df.columns else []
    sel_pos = st.multiselect("Positions", sorted(positions), default=sorted(positions))
    if sel_pos:
        df = df.filter(pl.col("position").is_in(sel_pos))

    # ── comparison table ─────────────────────────────────────────────
    st.subheader("Model Comparison")
    metric_cols = [c for c in ["position", "model", "mae", "rmse", "mbe", "spearman_rho", "pairwise_accuracy", "n_test"] if c in df.columns]
    styled = style_dataframe(
        df.select(metric_cols).to_pandas(),
        higher_is_better=["spearman_rho", "pairwise_accuracy"],
        lower_is_better=["mae", "rmse"],
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.divider()

    # ── radar chart: all models ───────────────────────────────────────
    if "spearman_rho" in df.columns and len(sel_pos) == 1:
        st.subheader("Model Comparison — Radar")
        radar_metrics = ["mae", "rmse", "spearman_rho", "pairwise_accuracy"]
        radar_metrics = [m for m in radar_metrics if m in df.columns]
        model_colors = {
            "ewm_recent": "#FF6B35",
            "lightgbm": "#4ECDC4",
            "ensemble_ewm_lgbm": "#A8E063",
            "historical_mean": "#888888",
        }
        fig = go.Figure()
        for model_name, color in model_colors.items():
            m_df = df.filter(pl.col("model") == model_name)
            if len(m_df) == 0:
                continue
            vals = [m_df[m].mean() for m in radar_metrics]
            norm_vals = []
            for i, m in enumerate(radar_metrics):
                all_vals = [df.filter(pl.col("model") == n)[m].mean() for n in model_colors if len(df.filter(pl.col("model") == n)) > 0]
                ref_max = max(all_vals) if all_vals else 1.0
                if m in ("mae", "rmse"):
                    norm_vals.append(1.0 - (vals[i] or 0) / (ref_max or 1))
                else:
                    norm_vals.append((vals[i] or 0))
            fig.add_trace(go.Scatterpolar(
                r=norm_vals + [norm_vals[0]],
                theta=radar_metrics + [radar_metrics[0]],
                fill="toself",
                name=model_name,
                line_color=color,
            ))
        fig.update_layout(
            polar=dict(bgcolor="#1A1F2E", radialaxis=dict(visible=True)),
            paper_bgcolor="#0D1117",
            font_color="#E8EAF0",
            legend_bgcolor="#1A1F2E",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── MAE bar chart ─────────────────────────────────────────────────
    if "mae" in df.columns:
        st.subheader("MAE by Position and Model")
        bar_df = df.select([c for c in ["position", "model", "mae"] if c in df.columns]).to_pandas()
        bar_df = bar_df[bar_df["model"] != "historical_mean"]
        fig_bar = px.bar(
            bar_df,
            x="position", y="mae", color="model",
            barmode="group",
            color_discrete_map={
                "ewm_recent": "#FF6B35",
                "lightgbm": "#4ECDC4",
                "ensemble_ewm_lgbm": "#A8E063",
            },
        )
        fig_bar.update_layout(
            paper_bgcolor="#0D1117",
            plot_bgcolor="#1A1F2E",
            font_color="#E8EAF0",
            yaxis_title="MAE (lower = better)",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # ── methodology note ─────────────────────────────────────────────
    st.subheader("Methodology")
    st.markdown("""
    **Walk-forward protocol:**
    - Train on seasons `[2016, ..., N-2]`
    - Validate on season `N-1` (for hyperparameter selection)
    - Test on season `N` (reported metrics)
    - Repeat for each N from 2019 through 2023 (5 total test seasons)

    **Point-in-time correctness:**
    - Each feature is computed only from prior-game data (shift-by-1 enforcement)
    - `available_at` timestamps track when each data row was published
    - `LeakageCheckError` raised if any feature uses future information

    **No data leakage:** None of the training data was ever exposed to the test set at any point.
    """)
