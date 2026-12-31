"""Model vs Market Research dashboard view.

Compares model probability estimates against market-implied probabilities
for the same events. Answers: does the model outperform market pricing?

Shows:
  - Scatter: model prob vs market implied prob
  - Calibration curves
  - Brier score comparison (model vs market)
  - Per-stat breakdown of agreement/disagreement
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

from style import inject_css


def _simulate_comparison_data(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic model-vs-market comparison for demo."""
    rng = np.random.default_rng(seed)
    true_prob = rng.beta(2, 2, n)
    model_prob = np.clip(true_prob + rng.normal(0, 0.07, n), 0.01, 0.99)
    market_prob = np.clip(true_prob + rng.normal(0, 0.05, n), 0.01, 0.99)
    outcomes = rng.binomial(1, true_prob)
    return pd.DataFrame({
        "model_prob": model_prob,
        "market_prob": market_prob,
        "outcome": outcomes,
        "stat_col": rng.choice(["passing_yards", "rushing_yards", "receiving_yards"], n),
        "player": [f"Player {i}" for i in rng.integers(0, 20, n)],
    })


def _brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probs - outcomes) ** 2))


def render() -> None:
    """Render model vs market research page."""
    inject_css()
    st.title("⚔️ Model vs Market Research")
    st.caption(
        "Compares model probability estimates against market-implied probabilities. "
        "Positive Brier score difference = model better calibrated than market."
    )

    st.info(
        "Requires matched market+model data from run_market_backtest.py output. "
        "Showing synthetic demo data below.",
        icon="📊",
    )

    bet_log_path = _repo_root / "reports" / "generated" / "market_backtest"
    csv_files = list(bet_log_path.glob("*_bet_log.csv")) if bet_log_path.exists() else []

    if csv_files:
        df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
        st.success(f"Loaded {len(df)} paper bets from {len(csv_files)} backtest file(s)")
    else:
        df = _simulate_comparison_data(200)
        st.warning("No backtest data found — showing synthetic demo data", icon="⚠️")

    # Ensure required columns exist for demo data
    if "market_prob" not in df.columns:
        rng = np.random.default_rng(99)
        df["market_prob"] = np.clip(
            df.get("model_prob", np.full(len(df), 0.5)) + rng.normal(0, 0.05, len(df)),
            0.01, 0.99
        )
    if "outcome" not in df.columns:
        df["outcome"] = df.get("model_prob", pd.Series(np.full(len(df), 0.5))).apply(
            lambda p: int(np.random.default_rng().binomial(1, p))
        )

    st.divider()

    # ── Brier score comparison ───────────────────────────────────────
    model_col = "model_prob"
    if model_col in df.columns and "outcome" in df.columns:
        bs_model = _brier_score(df["model_prob"].values, df["outcome"].values)
        bs_market = _brier_score(df["market_prob"].values, df["outcome"].values) if "market_prob" in df.columns else None

        col1, col2, col3 = st.columns(3)
        col1.metric("Model Brier Score", f"{bs_model:.4f}", help="Lower = better calibrated")
        if bs_market is not None:
            col2.metric("Market Brier Score", f"{bs_market:.4f}")
            delta = bs_market - bs_model
            col3.metric("Model Edge (ΔBrier)", f"{delta:+.4f}",
                        delta_color="normal" if delta > 0 else "inverse")

    # ── scatter: model vs market ─────────────────────────────────────
    if "model_prob" in df.columns and "market_prob" in df.columns:
        st.subheader("Model Probability vs Market Probability")
        fig = px.scatter(
            df.sample(min(500, len(df))),
            x="market_prob",
            y="model_prob",
            color="outcome" if "outcome" in df.columns else None,
            color_discrete_map={0: "#FF6B35", 1: "#4ECDC4"},
            labels={"market_prob": "Market Implied Prob", "model_prob": "Model Prob"},
            title="Model vs Market Probability (color = outcome)",
            opacity=0.6,
        )
        fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1,
                      line=dict(dash="dash", color="#FFD700"))
        fig.update_layout(
            plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e", font_color="#e0e0e0"
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── calibration curve ─────────────────────────────────────────────
    with st.expander("📐 Calibration Curves"):
        if "model_prob" in df.columns and "outcome" in df.columns:
            bins = np.linspace(0, 1, 11)
            bin_centers, model_fracs, market_fracs = [], [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (df["model_prob"] >= lo) & (df["model_prob"] < hi)
                if mask.sum() > 0:
                    bin_centers.append((lo + hi) / 2)
                    model_fracs.append(df.loc[mask, "outcome"].mean())
                    if "market_prob" in df.columns:
                        mm = (df["market_prob"] >= lo) & (df["market_prob"] < hi)
                        market_fracs.append(df.loc[mm, "outcome"].mean() if mm.sum() > 0 else np.nan)

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=bin_centers, y=model_fracs, mode="lines+markers",
                                      name="Model", line=dict(color="#A8E063")))
            if market_fracs:
                fig2.add_trace(go.Scatter(x=bin_centers, y=market_fracs, mode="lines+markers",
                                          name="Market", line=dict(color="#4ECDC4")))
            fig2.add_shape(type="line", x0=0, x1=1, y0=0, y1=1,
                           line=dict(dash="dash", color="#FFD700"))
            fig2.update_layout(
                title="Calibration Curve (perfect = diagonal)",
                xaxis_title="Predicted Probability", yaxis_title="Observed Frequency",
                plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e", font_color="#e0e0e0",
            )
            st.plotly_chart(fig2, use_container_width=True)

    with st.expander("📖 Methodology"):
        st.markdown("""
        **Brier Score** = mean((P_pred - outcome)²). Lower = better.

        **Model vs Market comparison:**
        - If BS_model < BS_market → model better calibrated
        - Difference in Brier scores needs CIs to be meaningful
        - Correlated outcomes (same game, same team) reduce effective sample size

        **Limitations of simulated data:** market prices here are synthetic.
        Real comparison requires archived orderbook data at prediction time.
        """)
