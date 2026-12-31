"""Model performance comparison view."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl

from style import style_dataframe

_reports = _repo_root / "reports" / "generated"


def render() -> None:
    """Render the model performance comparison page."""
    st.title("📊 Model Performance")
    st.caption("All metrics computed on held-out test seasons only. No train-set evaluation.")

    positions = st.session_state.get("sel_positions", ["WR"])

    # ── full pipeline results ────────────────────────────────────────
    full_path = _reports / "full_pipeline_results.csv"
    if not full_path.exists():
        st.warning("No pipeline results found. Run `scripts/run_full_pipeline.py` first.")
        return

    df = pl.read_csv(str(full_path))
    if positions:
        df = df.filter(pl.col("position").is_in(positions))

    if len(df) == 0:
        st.info(f"No results for selected positions: {positions}")
        return

    # ── summary table ────────────────────────────────────────────────
    st.subheader("Summary Table")
    display_cols = [c for c in ["position", "model", "mae", "rmse", "mbe", "spearman_rho", "pairwise_accuracy", "n_test"] if c in df.columns]
    styled = style_dataframe(
        df.select(display_cols).to_pandas(),
        higher_is_better=["spearman_rho", "pairwise_accuracy"],
        lower_is_better=["mae", "rmse"],
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.divider()

    # ── MAE comparison chart ─────────────────────────────────────────
    st.subheader("MAE by Position and Model")
    if "mae" in df.columns:
        fig = px.bar(
            df.to_pandas(),
            x="position",
            y="mae",
            color="model",
            barmode="group",
            title="Mean Absolute Error (lower is better)",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(
            plot_bgcolor="#1A1F2E",
            paper_bgcolor="#0D1117",
            font_color="#E8EAF0",
            legend_bgcolor="#1A1F2E",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Spearman ρ chart ─────────────────────────────────────────────
    st.subheader("Spearman ρ Rank Correlation by Position and Model")
    rho_df = df.filter(pl.col("spearman_rho").is_not_nan()) if "spearman_rho" in df.columns else df
    if len(rho_df) > 0 and "spearman_rho" in rho_df.columns:
        fig2 = px.bar(
            rho_df.to_pandas(),
            x="position",
            y="spearman_rho",
            color="model",
            barmode="group",
            title="Spearman Rank Correlation (higher is better)",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig2.update_layout(
            plot_bgcolor="#1A1F2E",
            paper_bgcolor="#0D1117",
            font_color="#E8EAF0",
            legend_bgcolor="#1A1F2E",
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # ── WR detail from baseline CSV ──────────────────────────────────
    wr_path = _reports / "wr_baselines_full.csv"
    if wr_path.exists():
        st.subheader("WR Baselines — 2016–2023 Detail")
        wr_df = pl.read_csv(str(wr_path))
        metric_cols = [c for c in wr_df.columns if c not in ("model", "position")]
        wr_styled = style_dataframe(
            wr_df.to_pandas(),
            higher_is_better=["spearman_rho", "pairwise_accuracy"],
            lower_is_better=["mae", "rmse"],
        )
        st.dataframe(wr_styled, use_container_width=True, hide_index=True)

    # ── LightGBM vs baselines ────────────────────────────────────────
    lgbm_path = _reports / "wr_lgbm_vs_baselines.csv"
    if lgbm_path.exists():
        st.subheader("WR — LightGBM vs Baselines")
        lgbm_df = pl.read_csv(str(lgbm_path))
        lgbm_styled = style_dataframe(
            lgbm_df.to_pandas(),
            higher_is_better=["spearman_rho", "pairwise_accuracy"],
            lower_is_better=["mae", "rmse"],
        )
        st.dataframe(lgbm_styled, use_container_width=True, hide_index=True)
