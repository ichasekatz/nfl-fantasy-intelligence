"""Predictability Intelligence dashboard view.

Shows player and stat-category predictability rankings, skill scores,
and historical accuracy metrics. Helps identify which players/stats
the model predicts most reliably vs. which are essentially noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import pandas as pd

from style import inject_css, style_dataframe

_POSITIONS = ["All", "QB", "RB", "WR", "TE"]
_STATS = ["receiving_yards", "rushing_yards", "passing_yards", "receptions", "fantasy_points_hppr"]
_RANK_BY = ["skill_score", "spearman_rho", "mae", "n_games"]


def render() -> None:
    """Render predictability intelligence page."""
    inject_css()
    st.title("🎯 Predictability Intelligence")
    st.caption(
        "Which players and stats does the model predict reliably? "
        "Skill score > 0 means the model beats a naive seasonal-average baseline."
    )

    st.info(
        "Predictability Lab requires running the full pipeline first to generate predictions. "
        "Use `scripts/run_full_pipeline.py` to produce prediction data.",
        icon="ℹ️",
    )

    col1, col2, col3 = st.columns(3)
    position_filter = col1.selectbox("Position", _POSITIONS)
    stat_filter = col2.selectbox("Stat", _STATS)
    rank_by = col3.selectbox("Rank By", _RANK_BY)

    top_n = st.slider("Top N players", min_value=5, max_value=50, value=20)

    # ── try to load cached predictability data ──────────────────────
    pred_path = _repo_root / "data" / "processed" / "predictability_lab.parquet"

    if pred_path.exists():
        df = pd.read_parquet(pred_path)
        if position_filter != "All":
            df = df[df["position"] == position_filter]
        df = df[df["stat_col"] == stat_filter]
        df = df.nlargest(top_n, rank_by) if rank_by != "mae" else df.nsmallest(top_n, rank_by)

        if df.empty:
            st.warning("No predictability data for selected filters.")
            return

        display_cols = ["player_name", "position", "stat_col", "n_games",
                        "skill_score", "spearman_rho", "mae", "bias"]
        df_display = df[[c for c in display_cols if c in df.columns]].copy()

        # Format floats
        for col in ["skill_score", "spearman_rho", "mae", "bias"]:
            if col in df_display.columns:
                df_display[col] = df_display[col].round(3)

        st.dataframe(
            style_dataframe(df_display),
            use_container_width=True,
            hide_index=True,
        )

        # ── summary metrics ──────────────────────────────────────────
        st.divider()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Players Analyzed", len(df))
        col2.metric("Avg Skill Score", f"{df['skill_score'].mean():.3f}" if "skill_score" in df.columns else "N/A")
        col3.metric("Avg Spearman ρ", f"{df['spearman_rho'].mean():.3f}" if "spearman_rho" in df.columns else "N/A")
        col4.metric("Avg MAE", f"{df['mae'].mean():.1f}" if "mae" in df.columns else "N/A")

        # ── skill score distribution ─────────────────────────────────
        if "skill_score" in df.columns:
            import plotly.express as px
            fig = px.histogram(
                df,
                x="skill_score",
                nbins=20,
                title=f"Skill Score Distribution — {stat_filter} ({position_filter})",
                color_discrete_sequence=["#A8E063"],
            )
            fig.add_vline(x=0, line_dash="dash", line_color="#FF6B35",
                          annotation_text="Baseline", annotation_position="top right")
            fig.update_layout(
                plot_bgcolor="#1a1a2e",
                paper_bgcolor="#1a1a2e",
                font_color="#e0e0e0",
                xaxis_title="Skill Score (> 0 = beats baseline)",
                yaxis_title="# Players",
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(f"No predictability data found at `{pred_path.relative_to(_repo_root)}`.")
        st.markdown("""
        **To generate predictability data:**
        ```bash
        python scripts/run_full_pipeline.py --seasons 2019 2020 2021 2022 2023
        ```
        Then run the PredictabilityLab on predictions output.
        """)

    # ── methodology ──────────────────────────────────────────────────
    with st.expander("📖 Skill Score Methodology"):
        st.markdown("""
        **Skill Score** = `1 - MAE / baseline_MAE`

        - **Baseline**: expanding season-average prediction per player
          (mean of all prior weekly stats in the season)
        - `skill_score > 0`: model outperforms naive averaging
        - `skill_score = 0`: model matches the baseline exactly
        - `skill_score < 0`: model underperforms the baseline
        - `skill_score = 1`: perfect predictions (MAE = 0)

        **Spearman ρ**: rank-order correlation between predicted and actual.
        Measures whether the model correctly identifies who performs better
        without caring about absolute magnitude.

        **Minimum games**: 8 weekly observations required to compute metrics.
        """)
