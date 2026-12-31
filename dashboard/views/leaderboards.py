"""Position leaderboards: top scorers and opportunity leaders."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl

from style import style_dataframe


@st.cache_data(ttl=3600, show_spinner=False)
def _load_std(seasons: tuple[int, ...]) -> pl.DataFrame:
    from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer
    data_root = _repo_root / "data"
    ingester = NflverseIngester(data_root=data_root)
    std = NflverseStandardizer()
    raw = ingester.fetch_weekly_stats(list(seasons))
    return std.standardize_weekly_stats(raw)


def render() -> None:
    """Render position leaderboards."""
    st.title("🏆 Leaderboards")
    st.caption("Aggregate stats across selected seasons. Regular + postseason only.")

    seasons = st.session_state.get("sel_seasons", (2020, 2023))
    all_seasons = tuple(range(seasons[0], seasons[1] + 1))
    positions = st.session_state.get("sel_positions", ["WR"])

    with st.spinner("Loading..."):
        try:
            df = _load_std(all_seasons)
        except Exception as exc:
            st.error(f"Data load failed: {exc}")
            return

    name_col = "player_display_name" if "player_display_name" in df.columns else "player_name"

    tabs = st.tabs(["Fantasy Points", "Receiving", "Rushing", "Opportunity"])

    with tabs[0]:
        st.subheader("Fantasy Points Leaderboard (Half-PPR)")
        agg = (
            df.filter(pl.col("position").is_in(positions) if positions else pl.lit(True))
            .group_by([name_col, "position", "team"])
            .agg([
                pl.col("fantasy_points_hppr").sum().alias("total_hppr"),
                pl.col("fantasy_points_hppr").mean().alias("avg_hppr"),
                pl.col("fantasy_points_hppr").max().alias("best_game"),
                pl.col("fantasy_points_hppr").count().alias("games"),
            ])
            .sort("total_hppr", descending=True)
            .head(50)
        )
        st.dataframe(
            style_dataframe(agg.to_pandas(), higher_is_better=["total_hppr", "avg_hppr", "best_game", "games"]),
            use_container_width=True, hide_index=True,
        )

    with tabs[1]:
        st.subheader("Receiving Leaders")
        recv_positions = [p for p in (positions or ["WR", "TE", "RB"]) if p in ["WR", "TE", "RB"]]
        recv = (
            df.filter(pl.col("position").is_in(recv_positions))
            .group_by([name_col, "position", "team"])
            .agg([
                pl.col("receptions").sum().alias("total_receptions"),
                pl.col("targets").sum().alias("total_targets"),
                pl.col("recv_yards").sum().alias("total_recv_yards"),
                pl.col("recv_tds").sum().alias("total_recv_tds"),
                pl.col("recv_air_yards").sum().alias("total_air_yards"),
            ])
            .sort("total_recv_yards", descending=True)
            .head(50)
        )
        st.dataframe(
            style_dataframe(recv.to_pandas(), higher_is_better=["total_receptions", "total_targets", "total_recv_yards", "total_recv_tds"]),
            use_container_width=True, hide_index=True,
        )

    with tabs[2]:
        st.subheader("Rushing Leaders")
        rush_positions = [p for p in (positions or ["RB", "QB"]) if p in ["RB", "QB"]]
        rush = (
            df.filter(pl.col("position").is_in(rush_positions))
            .group_by([name_col, "position", "team"])
            .agg([
                pl.col("rush_attempts").sum().alias("total_carries"),
                pl.col("rush_yards").sum().alias("total_rush_yards"),
                pl.col("rush_tds").sum().alias("total_rush_tds"),
            ])
            .sort("total_rush_yards", descending=True)
            .head(50)
        )
        st.dataframe(
            style_dataframe(rush.to_pandas(), higher_is_better=["total_carries", "total_rush_yards", "total_rush_tds"]),
            use_container_width=True, hide_index=True,
        )

    with tabs[3]:
        st.subheader("Opportunity Leaders (Target Share, Air Yards)")
        opp = (
            df.filter(
                pl.col("position").is_in(positions if positions else ["WR", "TE", "RB"])
                & pl.col("targets").gt(0)
            )
            .group_by([name_col, "position", "team"])
            .agg([
                pl.col("target_share").mean().alias("avg_target_share"),
                pl.col("air_yards_share").mean().alias("avg_air_yards_share"),
                pl.col("recv_air_yards").sum().alias("total_air_yards"),
                pl.col("targets").sum().alias("total_targets"),
                pl.col("targets").count().alias("games_with_targets"),
            ])
            .sort("avg_target_share", descending=True)
            .head(50)
        )
        st.dataframe(
            style_dataframe(opp.to_pandas(), higher_is_better=["avg_target_share", "avg_air_yards_share", "total_air_yards"]),
            use_container_width=True, hide_index=True,
        )
