"""Game Simulation dashboard view.

Interactive Monte Carlo simulation for DFS lineup construction research.
Enter predicted distributions for each player and simulate thousands of
possible game outcomes to get lineup total distributions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from style import inject_css

_DEFAULT_PLAYERS = [
    {"name": "Patrick Mahomes", "pos": "QB", "mean": 285.0, "std": 60.0},
    {"name": "Travis Kelce", "pos": "TE", "mean": 72.0, "std": 35.0},
    {"name": "Davante Adams", "pos": "WR", "mean": 85.0, "std": 40.0},
    {"name": "Derrick Henry", "pos": "RB", "mean": 90.0, "std": 45.0},
]


def _simulate_lineup_local(players: list[dict], n_sims: int, seed: int) -> dict:
    """Simulate lineup without importing full model."""
    rng = np.random.default_rng(seed)
    results = {}
    for p in players:
        mean = p["mean"]
        std = max(p["std"], 1.0)
        draws = rng.normal(loc=mean, scale=std, size=n_sims)
        draws = np.maximum(draws, 0.0)
        results[p["name"]] = {
            "draws": draws,
            "mean": float(draws.mean()),
            "p10": float(np.percentile(draws, 10)),
            "p50": float(np.percentile(draws, 50)),
            "p90": float(np.percentile(draws, 90)),
            "pos": p["pos"],
        }
    return results


def render() -> None:
    """Render game simulation page."""
    inject_css()
    st.title("🎰 Game Simulation")
    st.caption(
        "Monte Carlo simulation of predicted stat distributions. "
        "Enter model predictions to simulate thousands of possible game outcomes."
    )

    st.info("Enter predicted mean and std for each player below.", icon="📝")

    # ── player input table ───────────────────────────────────────────
    st.subheader("Player Projections")

    if "sim_players" not in st.session_state:
        st.session_state["sim_players"] = list(_DEFAULT_PLAYERS)

    players = st.session_state["sim_players"]

    cols_header = st.columns([2, 1, 1.5, 1.5, 0.5])
    cols_header[0].markdown("**Player**")
    cols_header[1].markdown("**Position**")
    cols_header[2].markdown("**Predicted Mean**")
    cols_header[3].markdown("**Std Dev**")
    cols_header[4].markdown("**Del**")

    to_remove = []
    for idx, p in enumerate(players):
        c1, c2, c3, c4, c5 = st.columns([2, 1, 1.5, 1.5, 0.5])
        p["name"] = c1.text_input(f"Name_{idx}", value=p["name"], label_visibility="collapsed")
        p["pos"] = c2.selectbox(f"Pos_{idx}", ["QB", "RB", "WR", "TE", "K", "DST"],
                                index=["QB", "RB", "WR", "TE"].index(p.get("pos", "WR"))
                                if p.get("pos") in ["QB", "RB", "WR", "TE"] else 0,
                                label_visibility="collapsed")
        p["mean"] = c3.number_input(f"Mean_{idx}", value=float(p["mean"]),
                                     min_value=0.0, step=1.0, label_visibility="collapsed")
        p["std"] = c4.number_input(f"Std_{idx}", value=float(p["std"]),
                                    min_value=0.1, step=1.0, label_visibility="collapsed")
        if c5.button("✕", key=f"del_{idx}"):
            to_remove.append(idx)

    for idx in reversed(to_remove):
        players.pop(idx)

    if st.button("+ Add Player"):
        players.append({"name": "New Player", "pos": "WR", "mean": 60.0, "std": 30.0})
        st.rerun()

    # ── simulation controls ──────────────────────────────────────────
    st.divider()
    col1, col2 = st.columns(2)
    n_sims = col1.select_slider("Monte Carlo simulations", [1_000, 5_000, 10_000, 50_000], value=10_000)
    seed = col2.number_input("Random seed", value=42, min_value=0)

    if st.button("🎲 Run Simulation", type="primary") and players:
        with st.spinner(f"Running {n_sims:,} simulations..."):
            results = _simulate_lineup_local(players, n_sims=n_sims, seed=int(seed))

        st.success(f"Simulation complete: {n_sims:,} draws per player")
        st.divider()

        # ── summary table ─────────────────────────────────────────────
        st.subheader("Player Projections Summary")
        import pandas as pd
        summary_rows = []
        for name, r in results.items():
            summary_rows.append({
                "Player": name,
                "Pos": r["pos"],
                "Mean": f"{r['mean']:.1f}",
                "P10": f"{r['p10']:.1f}",
                "Median": f"{r['p50']:.1f}",
                "P90": f"{r['p90']:.1f}",
            })
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        # ── lineup total distribution ─────────────────────────────────
        total = sum(r["draws"] for r in results.values())
        st.subheader("Lineup Total Distribution")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Mean Total", f"{total.mean():.1f}")
        col2.metric("P10", f"{np.percentile(total, 10):.1f}")
        col3.metric("P50 (Median)", f"{np.percentile(total, 50):.1f}")
        col4.metric("P90", f"{np.percentile(total, 90):.1f}")

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=total,
            nbinsx=60,
            name="Lineup Total",
            marker_color="#A8E063",
            opacity=0.8,
        ))
        fig.update_layout(
            title="Lineup Total Points Distribution",
            xaxis_title="Total Fantasy Points",
            yaxis_title="Frequency",
            plot_bgcolor="#1a1a2e",
            paper_bgcolor="#1a1a2e",
            font_color="#e0e0e0",
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── individual distributions ─────────────────────────────────
        with st.expander("Individual Player Distributions"):
            fig2 = go.Figure()
            colors = ["#FF6B35", "#4ECDC4", "#A8E063", "#FFD700", "#C084FC", "#F472B6"]
            for i, (name, r) in enumerate(results.items()):
                fig2.add_trace(go.Violin(
                    y=r["draws"],
                    name=f"{name} ({r['pos']})",
                    box_visible=True,
                    meanline_visible=True,
                    line_color=colors[i % len(colors)],
                ))
            fig2.update_layout(
                title="Per-Player Stat Distributions",
                yaxis_title="Stat Value",
                plot_bgcolor="#1a1a2e",
                paper_bgcolor="#1a1a2e",
                font_color="#e0e0e0",
                showlegend=False,
            )
            st.plotly_chart(fig2, use_container_width=True)
