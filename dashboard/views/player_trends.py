"""Player trend explorer: rolling fantasy stats over time."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl


@st.cache_data(ttl=3600, show_spinner=False)
def _load_std(seasons: tuple[int, ...]) -> pl.DataFrame:
    """Load standardized weekly stats for given seasons.

    Args:
        seasons (tuple[int, ...]): Season years to load.

    Returns:
        Standardized weekly stats DataFrame.
    """
    from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer
    data_root = _repo_root / "data"
    ingester = NflverseIngester(data_root=data_root)
    std = NflverseStandardizer()
    raw = ingester.fetch_weekly_stats(list(seasons))
    return std.standardize_weekly_stats(raw)


def render() -> None:
    """Render the player trends page."""
    st.title("📈 Player Trends")
    st.caption("Rolling fantasy points and opportunity metrics over time.")

    seasons = st.session_state.get("sel_seasons", (2020, 2023))
    all_seasons = tuple(range(seasons[0], seasons[1] + 1))

    with st.spinner("Loading weekly stats..."):
        try:
            df = _load_std(all_seasons)
        except Exception as exc:
            st.error(f"Data load failed: {exc}")
            return

    name_col = "player_display_name" if "player_display_name" in df.columns else "player_name"
    all_names = sorted(df[name_col].drop_nulls().unique().to_list())

    col1, col2 = st.columns([1, 3])
    with col1:
        sel_names = st.multiselect(
            "Players",
            all_names,
            default=[n for n in ["Justin Jefferson", "Tyreek Hill", "Davante Adams"] if n in all_names][:2],
        )
        metric = st.selectbox(
            "Metric",
            ["fantasy_points_hppr", "targets", "recv_yards", "target_share", "air_yards_share", "recv_air_yards"],
        )
        window = st.slider("Rolling window (games)", 1, 10, 3)

    with col2:
        if not sel_names:
            st.info("Select at least one player.")
            return

        fig = go.Figure()
        colors = ["#FF6B35", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7"]

        for i, pname in enumerate(sel_names):
            player_df = (
                df.filter(pl.col(name_col) == pname)
                .sort(["season", "week"])
                .with_columns(
                    (pl.col("season").cast(pl.Utf8) + "_W" + pl.col("week").cast(pl.Utf8))
                    .alias("game_label")
                )
            )
            if len(player_df) == 0:
                continue

            vals = player_df[metric].to_list() if metric in player_df.columns else []
            labels = player_df["game_label"].to_list()

            # Simple rolling mean
            rolled = []
            for j in range(len(vals)):
                start = max(0, j - window + 1)
                chunk = [v for v in vals[start : j + 1] if v is not None]
                rolled.append(sum(chunk) / len(chunk) if chunk else None)

            color = colors[i % len(colors)]
            fig.add_trace(go.Scatter(
                x=labels,
                y=vals,
                mode="markers",
                name=f"{pname} (actual)",
                marker=dict(color=color, size=5, opacity=0.4),
                showlegend=True,
            ))
            fig.add_trace(go.Scatter(
                x=labels,
                y=rolled,
                mode="lines",
                name=f"{pname} (L{window} avg)",
                line=dict(color=color, width=2),
            ))

        fig.update_layout(
            title=f"{metric} — {window}-game rolling average",
            plot_bgcolor="#1A1F2E",
            paper_bgcolor="#0D1117",
            font_color="#E8EAF0",
            legend_bgcolor="#1A1F2E",
            xaxis=dict(tickangle=45, showgrid=False),
            yaxis=dict(gridcolor="#2D3550"),
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)
