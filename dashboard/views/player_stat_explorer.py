"""Player Stat Explorer dashboard view.

Deep-dive into a single player's statistical history, trends, and model context.

Shows:
  - Game-by-game stat timeline
  - Rolling averages (3/5/season)
  - Position rank over time
  - Opportunity metrics (target share, snap pct)
  - Injury context flags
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


def _load_weekly(stat_col: str) -> pd.DataFrame | None:
    """Load standardized weekly stats parquet if available."""
    p = _repo_root / "data" / "processed" / "standardized_weekly_stats.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return None


def _simulate_player(name: str, n: int = 100, seed: int = 0, stat: str = "receiving_yards") -> pd.DataFrame:
    """Generate synthetic single-player history."""
    rng = np.random.default_rng(seed)
    base = 65 if stat == "receiving_yards" else 150 if stat == "passing_yards" else 55
    vals = np.clip(base + rng.normal(0, 20, n) + 5 * np.sin(np.linspace(0, 6, n)), 0, None)
    seasons = np.repeat([2022, 2023, 2024], [34, 33, 33])[:n]
    weeks = np.tile(np.arange(1, 18), 6)[:n]
    target_share = np.clip(0.25 + rng.normal(0, 0.05, n), 0, 0.5)
    snap_pct = np.clip(0.75 + rng.normal(0, 0.08, n), 0.3, 1.0)
    return pd.DataFrame({
        "season": seasons, "week": weeks,
        "player_name": name, "position": "WR",
        stat: vals,
        "target_share": target_share,
        "snap_pct": snap_pct,
        "fantasy_points_hppr": np.clip(vals * 0.1 + rng.exponential(2, n), 0, None),
    })


def render() -> None:
    """Render player stat explorer page."""
    inject_css()
    st.title("🔎 Player Stat Explorer")
    st.caption("Game-by-game deep-dive into individual player performance trends.")

    # ── Load data ────────────────────────────────────────────────────
    all_df = _load_weekly("receiving_yards")
    using_real = all_df is not None

    if using_real:
        stat_options = [c for c in ["receiving_yards", "rushing_yards", "passing_yards", "targets"]
                        if c in all_df.columns]
    else:
        stat_options = ["receiving_yards", "rushing_yards", "passing_yards"]
        st.info("No processed data found. Showing synthetic demo.", icon="📊")

    col1, col2 = st.columns([2, 1])
    sel_stat = col1.selectbox("Stat", stat_options)

    if using_real and "player_name" in all_df.columns:
        player_names = sorted(all_df["player_name"].dropna().unique())
        sel_player = col2.selectbox("Player", player_names)
        player_df = all_df[all_df["player_name"] == sel_player].copy()
    else:
        sel_player = col2.text_input("Player", "Tyreek Hill")
        player_df = _simulate_player(sel_player, stat=sel_stat)

    if player_df.empty:
        st.warning("No data for selected player.")
        return

    player_df = player_df.sort_values(["season", "week"]).reset_index(drop=True)

    if sel_stat not in player_df.columns:
        st.warning(f"Stat '{sel_stat}' not available for this player.")
        return

    # ── Rolling averages ─────────────────────────────────────────────
    player_df["roll3"] = player_df[sel_stat].rolling(3, min_periods=1).mean()
    player_df["roll5"] = player_df[sel_stat].rolling(5, min_periods=1).mean()
    player_df["idx"] = range(len(player_df))
    player_df["label"] = player_df["season"].astype(str) + " W" + player_df["week"].astype(str)

    # Summary
    recent5 = player_df[sel_stat].tail(5).mean()
    season_avg = player_df[sel_stat].mean()
    best = player_df[sel_stat].max()

    c1, c2, c3 = st.columns(3)
    c1.metric("Last 5 Avg", f"{recent5:.1f}")
    c2.metric("Season Avg", f"{season_avg:.1f}")
    c3.metric("Best Game", f"{best:.1f}")

    st.divider()

    # ── Timeline chart ───────────────────────────────────────────────
    fig = go.Figure()
    fig.add_trace(go.Bar(x=player_df["label"], y=player_df[sel_stat],
                         name="Actual", marker_color="#4ECDC4", opacity=0.6))
    fig.add_trace(go.Scatter(x=player_df["label"], y=player_df["roll3"],
                             name="L3 Avg", line=dict(color="#FFD700", width=2)))
    fig.add_trace(go.Scatter(x=player_df["label"], y=player_df["roll5"],
                             name="L5 Avg", line=dict(color="#FF6B35", width=2, dash="dash")))
    fig.update_layout(
        title=f"{sel_player} — {sel_stat}",
        xaxis_title="Week", yaxis_title=sel_stat,
        plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e", font_color="#e0e0e0",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    # Tick only every 5 weeks to avoid clutter
    tick_positions = player_df["label"].iloc[::5].tolist()
    fig.update_xaxes(tickvals=tick_positions, tickangle=45)
    st.plotly_chart(fig, use_container_width=True)

    # ── Opportunity metrics ──────────────────────────────────────────
    if "target_share" in player_df.columns or "snap_pct" in player_df.columns:
        with st.expander("📐 Opportunity Metrics"):
            opp_cols = [c for c in ["target_share", "snap_pct", "air_yards_share"] if c in player_df.columns]
            if opp_cols:
                fig2 = go.Figure()
                for col in opp_cols:
                    fig2.add_trace(go.Scatter(x=player_df["label"], y=player_df[col],
                                              name=col, mode="lines+markers"))
                fig2.update_layout(
                    yaxis_tickformat=".0%",
                    plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e", font_color="#e0e0e0",
                )
                st.plotly_chart(fig2, use_container_width=True)

    # ── Game log table ───────────────────────────────────────────────
    with st.expander("📋 Game Log"):
        show_cols = ["season", "week", sel_stat, "roll3", "roll5"]
        show_cols += [c for c in ["target_share", "snap_pct", "fantasy_points_hppr"] if c in player_df.columns]
        tbl = player_df[show_cols].tail(32).sort_values(["season", "week"], ascending=False)
        tbl[sel_stat] = tbl[sel_stat].round(1)
        tbl["roll3"] = tbl["roll3"].round(1)
        tbl["roll5"] = tbl["roll5"].round(1)
        st.dataframe(tbl.reset_index(drop=True), use_container_width=True)
