"""Probability Distribution Explorer dashboard view.

Interactive visualization of model probability distributions for any
player+stat combo. Answers: what's the full predicted distribution look like?

Shows:
  - PDF/CDF with quantile markers
  - Threshold probability calculator
  - Comparison of multiple players
  - Distribution parameters table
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
import pandas as pd
from scipy import stats as scipy_stats  # type: ignore[import]

from style import inject_css

_STAT_DEFAULTS: dict[str, tuple[float, float]] = {
    "passing_yards": (260.0, 55.0),
    "rushing_yards": (65.0, 25.0),
    "receiving_yards": (70.0, 28.0),
    "rushing_tds": (0.6, 0.5),
    "receiving_tds": (0.4, 0.4),
    "receptions": (5.5, 2.5),
    "targets": (7.0, 3.0),
}


def _build_distribution(mean: float, std: float) -> tuple[np.ndarray, np.ndarray]:
    """Return x, pdf arrays clipped at 0."""
    lo = max(0.0, mean - 4 * std)
    hi = mean + 4 * std
    x = np.linspace(lo, hi, 300)
    pdf = scipy_stats.norm.pdf(x, loc=mean, scale=std)
    return x, pdf


def render() -> None:
    """Render probability distribution explorer page."""
    inject_css()
    st.title("🎲 Probability Distribution Explorer")
    st.caption("Explore predicted outcome distributions for any player + stat combination.")

    with st.expander("ℹ️ Methodology"):
        st.markdown("""
        Distributions are Gaussian approximations from the **StatDistributionModel**:

        - Mean = WeightedAverageEnsemble point prediction
        - σ = derived from LightGBM quantile regression (p10/p90 spread)
        - σ = (p90 − p10) / (2 × 1.282)

        Left-tail truncated at 0 (stats can't be negative) — displayed but not formally corrected.
        For game-time decisions, use the Threshold Calculator for precise P(over/under).
        """)

    # ── Player builder ───────────────────────────────────────────────
    if "dist_players" not in st.session_state:
        st.session_state["dist_players"] = [
            {"name": "Player A", "stat": "receiving_yards", "mean": 70.0, "std": 28.0},
        ]

    dist_players = st.session_state["dist_players"]

    for i, p in enumerate(dist_players):
        c1, c2, c3, c4, c5 = st.columns([2, 2, 1.5, 1.5, 0.5])
        dist_players[i]["name"] = c1.text_input("Name", p["name"], key=f"dn_{i}")
        stat_sel = c2.selectbox("Stat", list(_STAT_DEFAULTS.keys()), key=f"ds_{i}",
                                index=list(_STAT_DEFAULTS.keys()).index(p["stat"]) if p["stat"] in _STAT_DEFAULTS else 0)
        dist_players[i]["stat"] = stat_sel
        default_mean, default_std = _STAT_DEFAULTS.get(stat_sel, (60.0, 20.0))
        dist_players[i]["mean"] = c3.number_input("Mean", value=float(p.get("mean", default_mean)),
                                                   min_value=0.0, key=f"dm_{i}")
        dist_players[i]["std"] = c4.number_input("Std σ", value=float(p.get("std", default_std)),
                                                  min_value=0.5, key=f"dstd_{i}")
        if len(dist_players) > 1 and c5.button("✕", key=f"drm_{i}"):
            st.session_state["dist_players"].pop(i)
            st.rerun()

    if st.button("+ Add Player") and len(dist_players) < 5:
        st.session_state["dist_players"].append(
            {"name": f"Player {len(dist_players) + 1}", "stat": "receiving_yards", "mean": 60.0, "std": 20.0}
        )
        st.rerun()

    threshold = st.number_input("Threshold (for P calc)", value=60.0, min_value=0.0, step=5.0)

    st.divider()

    # ── PDF chart ────────────────────────────────────────────────────
    colors = px.colors.qualitative.Set2
    fig = go.Figure()

    prob_rows = []
    for idx, p in enumerate(dist_players):
        mean, std = p["mean"], p["std"]
        x, pdf = _build_distribution(mean, std)
        color = colors[idx % len(colors)]
        fig.add_trace(go.Scatter(
            x=x, y=pdf, name=f"{p['name']} ({p['stat']})",
            line=dict(color=color, width=2), fill="tozeroy", fillcolor=color.replace("rgb", "rgba").replace(")", ",0.15)"),
        ))

        # Quantile markers
        for q, label in [(0.1, "p10"), (0.5, "p50"), (0.9, "p90")]:
            qv = scipy_stats.norm.ppf(q, loc=mean, scale=std)
            fig.add_vline(x=max(0, qv), line_dash="dot", line_color=color, opacity=0.4,
                          annotation_text=f"{label}: {max(0, qv):.0f}", annotation_position="top")

        p_over = float(1 - scipy_stats.norm.cdf(threshold, loc=mean, scale=std))
        p_under = 1 - p_over
        prob_rows.append({
            "Player": p["name"],
            "Stat": p["stat"],
            "Mean": f"{mean:.1f}",
            "Std σ": f"{std:.1f}",
            f"P(> {threshold:.0f})": f"{p_over:.1%}",
            f"P(< {threshold:.0f})": f"{p_under:.1%}",
            "p10": f"{max(0, scipy_stats.norm.ppf(0.1, mean, std)):.1f}",
            "p50": f"{scipy_stats.norm.ppf(0.5, mean, std):.1f}",
            "p90": f"{scipy_stats.norm.ppf(0.9, mean, std):.1f}",
        })

    fig.add_vline(x=threshold, line_dash="dash", line_color="#FFD700", line_width=2,
                  annotation_text=f"Threshold: {threshold:.0f}", annotation_font_color="#FFD700")
    fig.update_layout(
        title="Predicted Outcome Distributions",
        xaxis_title="Stat Value",
        yaxis_title="Probability Density",
        plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e", font_color="#e0e0e0",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Summary table ─────────────────────────────────────────────────
    st.subheader("Distribution Summary")
    st.dataframe(pd.DataFrame(prob_rows), use_container_width=True)

    # ── CDF view ──────────────────────────────────────────────────────
    with st.expander("📈 Cumulative Distribution (CDF)"):
        fig_cdf = go.Figure()
        for idx, p in enumerate(dist_players):
            mean, std = p["mean"], p["std"]
            x = np.linspace(max(0, mean - 4 * std), mean + 4 * std, 300)
            cdf = scipy_stats.norm.cdf(x, loc=mean, scale=std)
            color = colors[idx % len(colors)]
            fig_cdf.add_trace(go.Scatter(x=x, y=cdf, name=p["name"], line=dict(color=color, width=2)))
        fig_cdf.add_vline(x=threshold, line_dash="dash", line_color="#FFD700")
        fig_cdf.add_hline(y=0.5, line_dash="dot", line_color="#aaa")
        fig_cdf.update_layout(
            yaxis_tickformat=".0%",
            xaxis_title="Stat Value", yaxis_title="P(X ≤ x)",
            plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e", font_color="#e0e0e0",
        )
        st.plotly_chart(fig_cdf, use_container_width=True)
