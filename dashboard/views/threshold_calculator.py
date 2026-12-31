"""Threshold Probability Calculator dashboard view.

Interactive tool for computing P(stat > threshold) from fitted
StatDistributionModel predictions. Useful for evaluating player
props, DFS projections, and game-week preparation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import numpy as np
import plotly.graph_objects as go
from scipy import stats

from style import inject_css

_STAT_DEFAULTS: dict[str, dict] = {
    "passing_yards": {"mean": 265.0, "std": 60.0, "threshold": 249.5, "unit": "yards"},
    "rushing_yards": {"mean": 72.0, "std": 35.0, "threshold": 59.5, "unit": "yards"},
    "receiving_yards": {"mean": 58.0, "std": 38.0, "threshold": 49.5, "unit": "yards"},
    "receptions": {"mean": 5.2, "std": 2.8, "threshold": 4.5, "unit": "catches"},
    "fantasy_points_hppr": {"mean": 14.0, "std": 8.0, "threshold": 12.5, "unit": "pts"},
}


def _gaussian_prob_over(mean: float, std: float, threshold: float) -> float:
    """P(X > threshold) under Gaussian(mean, std)."""
    if std <= 0:
        return 1.0 if mean > threshold else 0.0
    return 1.0 - stats.norm.cdf(threshold, loc=mean, scale=std)


def _plot_distribution(
    mean: float,
    std: float,
    threshold: float,
    stat_col: str,
    p_over: float,
) -> go.Figure:
    """Plot Gaussian PDF with shaded over/under regions."""
    x = np.linspace(max(0, mean - 3.5 * std), mean + 3.5 * std, 400)
    y = stats.norm.pdf(x, loc=mean, scale=std)

    x_over = x[x >= threshold]
    y_over = stats.norm.pdf(x_over, loc=mean, scale=std)
    x_under = x[x <= threshold]
    y_under = stats.norm.pdf(x_under, loc=mean, scale=std)

    fig = go.Figure()

    # Under region
    fig.add_trace(go.Scatter(
        x=np.concatenate([x_under, [threshold, threshold, x_under[0]]]),
        y=np.concatenate([y_under, [y_under[-1] if len(y_under) else 0, 0, 0]]),
        fill="toself",
        fillcolor="rgba(255,107,53,0.3)",
        line=dict(color="rgba(0,0,0,0)"),
        name=f"Under {threshold} ({100*(1-p_over):.1f}%)",
    ))

    # Over region
    fig.add_trace(go.Scatter(
        x=np.concatenate([[threshold], x_over, [x_over[-1] if len(x_over) else threshold, threshold]]),
        y=np.concatenate([[0], y_over, [0, 0]]),
        fill="toself",
        fillcolor="rgba(78,205,196,0.4)",
        line=dict(color="rgba(0,0,0,0)"),
        name=f"Over {threshold} ({100*p_over:.1f}%)",
    ))

    # PDF curve
    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode="lines",
        line=dict(color="#A8E063", width=2),
        name="Probability density",
    ))

    # Threshold line
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#FFD700",
        annotation_text=f"Line: {threshold}",
        annotation_position="top",
    )

    # Mean line
    fig.add_vline(
        x=mean,
        line_dash="dot",
        line_color="#e0e0e0",
        annotation_text=f"Model mean: {mean:.1f}",
        annotation_position="bottom",
    )

    unit = _STAT_DEFAULTS.get(stat_col, {}).get("unit", "")
    fig.update_layout(
        title=f"{stat_col.replace('_', ' ').title()} — Predicted Distribution",
        xaxis_title=f"Stat value ({unit})" if unit else "Stat value",
        yaxis_title="Probability density",
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="#1a1a2e",
        font_color="#e0e0e0",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def render() -> None:
    """Render threshold probability calculator page."""
    inject_css()
    st.title("🎲 Threshold Probability Calculator")
    st.caption(
        "Compute P(stat > threshold) from a predicted Gaussian distribution. "
        "Enter model estimates manually or pull from prediction pipeline output."
    )

    # ── stat selection ───────────────────────────────────────────────
    col1, col2 = st.columns(2)
    stat_col = col1.selectbox("Stat Category", list(_STAT_DEFAULTS.keys()))
    defaults = _STAT_DEFAULTS[stat_col]

    # ── distribution inputs ──────────────────────────────────────────
    st.subheader("Distribution Parameters")
    col1, col2, col3 = st.columns(3)
    mean = col1.number_input(
        "Predicted Mean", value=defaults["mean"], step=1.0, format="%.1f"
    )
    std = col2.number_input(
        "Predicted Std Dev", value=defaults["std"], min_value=0.1, step=1.0, format="%.1f"
    )
    threshold = col3.number_input(
        "Prop Line (threshold)", value=defaults["threshold"], step=0.5, format="%.1f"
    )

    direction = st.radio("Direction", ["Over", "Under", "Between"], horizontal=True)

    if direction == "Between":
        threshold_hi = st.number_input(
            "Upper Threshold", value=threshold + 50.0, step=0.5, format="%.1f"
        )
    else:
        threshold_hi = None

    # ── computation ──────────────────────────────────────────────────
    p_over = _gaussian_prob_over(mean, std, threshold)
    p_under = 1.0 - p_over

    if direction == "Over":
        prob = p_over
    elif direction == "Under":
        prob = p_under
    else:
        p_over_hi = _gaussian_prob_over(mean, std, threshold_hi or (threshold + 50))
        prob = p_over - p_over_hi

    # ── metrics ──────────────────────────────────────────────────────
    st.divider()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(f"P({direction})", f"{prob*100:.1f}%")
    col2.metric("Predicted Mean", f"{mean:.1f}")
    col3.metric("Std Dev", f"{std:.1f}")
    col4.metric("Mean vs Line", f"{mean - threshold:+.1f}")

    # ── Kalshi/Polymarket break-even comparison ──────────────────────
    with st.expander("📊 Break-Even Analysis"):
        st.markdown("Compare model probability against a hypothetical market price.")
        col1, col2 = st.columns(2)
        market_price = col1.number_input(
            "Market YES Price (0–1)", value=0.52, min_value=0.01, max_value=0.99, step=0.01
        )
        fee_rate = col2.number_input(
            "Platform Fee", value=0.07, min_value=0.0, max_value=0.15, step=0.01
        )
        breakeven = market_price / (1 - fee_rate)
        edge = prob - breakeven

        col1, col2, col3 = st.columns(3)
        col1.metric("Break-Even Prob", f"{breakeven*100:.1f}%")
        col2.metric("Model Edge", f"{edge*100:+.2f}%",
                    delta_color="normal" if edge > 0 else "inverse")
        col3.metric("Net EV (per $1)", f"${prob - market_price - fee_rate*prob:.4f}")

        if edge > 0:
            st.success(f"Model favors YES by {edge*100:.2f}% above break-even.")
        else:
            st.error(f"Model does NOT support YES at this price (edge: {edge*100:.2f}%).")

    # ── distribution plot ─────────────────────────────────────────────
    fig = _plot_distribution(mean, std, threshold, stat_col, p_over)
    st.plotly_chart(fig, use_container_width=True)

    # ── quantile table ─────────────────────────────────────────────
    with st.expander("📋 Quantile Table"):
        quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        rows = [{
            "Percentile": f"P{int(q*100)}",
            "Value": f"{stats.norm.ppf(q, loc=mean, scale=std):.1f}",
            f"P(over threshold={threshold})": f"{_gaussian_prob_over(stats.norm.ppf(q, loc=mean, scale=std), std, threshold)*100:.1f}%",
        } for q in quantiles]
        import pandas as pd
        st.table(pd.DataFrame(rows))
