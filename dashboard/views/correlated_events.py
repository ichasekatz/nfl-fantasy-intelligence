"""Correlated Event Explorer dashboard view.

Explores joint probability of multiple player-stat events using
Gaussian copula simulation. Answers: what's P(A AND B) for correlated players?

Shows:
  - Joint probability heatmap
  - Scatter of simulated outcomes (player A vs player B)
  - Correlation matrix across player lineup
  - P(both over), P(both under), P(split) for pairs
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from scipy import stats as scipy_stats  # type: ignore[import]

from style import inject_css


def _gaussian_copula_sim(
    means: list[float],
    stds: list[float],
    corr_matrix: np.ndarray,
    n_sims: int = 10_000,
    seed: int = 0,
) -> np.ndarray:
    """Simulate correlated player outcomes via Gaussian copula.

    Args:
        means (list[float]): Predicted mean per player.
        stds (list[float]): Predicted std per player.
        corr_matrix (np.ndarray): Correlation matrix (n_players × n_players).
        n_sims (int): Number of simulations.
        seed (int): RNG seed.

    Returns:
        np.ndarray of shape (n_sims, n_players) — clipped at 0.
    """
    rng = np.random.default_rng(seed)
    n = len(means)
    # Draw correlated standard normals
    chol = np.linalg.cholesky(corr_matrix)
    z = rng.standard_normal((n_sims, n)) @ chol.T
    # Map to marginals
    sims = np.zeros_like(z)
    for i in range(n):
        sims[:, i] = means[i] + stds[i] * z[:, i]
    return np.clip(sims, 0, None)


def render() -> None:
    """Render correlated event explorer page."""
    inject_css()
    st.title("🔗 Correlated Event Explorer")
    st.caption(
        "Joint probability of multiple player outcomes using Gaussian copula simulation. "
        "Accounts for game-environment correlation (same QB/team)."
    )

    with st.expander("ℹ️ Methodology"):
        st.markdown("""
        **Gaussian Copula approach:**
        1. Each player's marginal distribution = N(predicted_mean, sigma)
        2. Correlate via Cholesky decomposition of the correlation matrix
        3. Transform back to player-specific marginals
        4. Clip at 0 (stats can't be negative)

        **Limitations:**
        - Correlation structure is user-specified here (no data-driven estimation)
        - Gaussian copula underestimates tail dependence vs t-copula
        - Zero-inflation (player sits/DNP) not modeled
        """)

    st.subheader("Player Setup")

    # ── Player input ─────────────────────────────────────────────────
    if "corr_players" not in st.session_state:
        st.session_state["corr_players"] = [
            {"name": "QB1", "mean": 280.0, "std": 45.0, "threshold": 250.0},
            {"name": "WR1", "mean": 75.0, "std": 20.0, "threshold": 60.0},
            {"name": "WR2", "mean": 55.0, "std": 18.0, "threshold": 50.0},
        ]

    players = st.session_state["corr_players"]
    n_players = len(players)

    # Edit table
    for i, p in enumerate(players):
        c1, c2, c3, c4, c5 = st.columns([2, 1.5, 1.5, 1.5, 0.5])
        players[i]["name"] = c1.text_input("Name", p["name"], key=f"cn_{i}")
        players[i]["mean"] = c2.number_input("Mean", value=float(p["mean"]), min_value=0.0, key=f"cm_{i}")
        players[i]["std"] = c3.number_input("Std", value=float(p["std"]), min_value=1.0, key=f"cs_{i}")
        players[i]["threshold"] = c4.number_input("Threshold", value=float(p["threshold"]), min_value=0.0, key=f"ct_{i}")
        if n_players > 2 and c5.button("✕", key=f"rm_{i}"):
            st.session_state["corr_players"].pop(i)
            st.rerun()

    if st.button("+ Add Player") and n_players < 6:
        st.session_state["corr_players"].append(
            {"name": f"P{n_players + 1}", "mean": 60.0, "std": 20.0, "threshold": 50.0}
        )
        st.rerun()

    st.divider()

    # ── Correlation matrix input ─────────────────────────────────────
    st.subheader("Correlation Matrix")
    st.caption("Off-diagonal = how correlated players are (same team QB↔WR ≈ 0.3-0.5; opponents ≈ 0.0)")

    n = len(players)
    names = [p["name"] for p in players]

    # Build editable correlation matrix (upper triangle only)
    corr_vals: dict[tuple[int, int], float] = {}
    if n > 1:
        cols = st.columns(n - 1)
        idx = 0
        for i in range(n):
            for j in range(i + 1, n):
                col_idx = idx % (n - 1)
                corr_vals[(i, j)] = cols[col_idx].slider(
                    f"{names[i]}↔{names[j]}",
                    min_value=-0.9, max_value=0.9,
                    value=0.3 if j == i + 1 else 0.0,
                    step=0.05, key=f"corr_{i}_{j}",
                )
                idx += 1

    # Build symmetric positive-definite matrix
    C = np.eye(n)
    for (i, j), v in corr_vals.items():
        C[i, j] = v
        C[j, i] = v
    # Nearest PD if needed
    eigvals = np.linalg.eigvalsh(C)
    if eigvals.min() < 1e-6:
        C = C + (abs(eigvals.min()) + 1e-4) * np.eye(n)
        # Re-normalize diagonal
        d = np.sqrt(np.diag(C))
        C = C / np.outer(d, d)

    n_sims = st.slider("Simulations", 1_000, 50_000, 10_000, step=1_000)

    if st.button("🎲 Run Correlated Simulation", type="primary"):
        means = [p["mean"] for p in players]
        stds = [p["std"] for p in players]
        thresholds = [p["threshold"] for p in players]

        sims = _gaussian_copula_sim(means, stds, C, n_sims=n_sims)

        st.divider()
        st.subheader("Joint Probability Results")

        # Individual P(over threshold)
        prob_cols = st.columns(n)
        for i, p in enumerate(players):
            prob = float((sims[:, i] > thresholds[i]).mean())
            prob_cols[i].metric(f"P({p['name']} > {thresholds[i]:.0f})", f"{prob:.1%}")

        # Pairwise joint probabilities
        if n >= 2:
            st.subheader("Pairwise Joint Events")
            pair_rows = []
            for i in range(n):
                for j in range(i + 1, n):
                    both_over = float(((sims[:, i] > thresholds[i]) & (sims[:, j] > thresholds[j])).mean())
                    both_under = float(((sims[:, i] < thresholds[i]) & (sims[:, j] < thresholds[j])).mean())
                    split = 1.0 - both_over - both_under
                    pair_rows.append({
                        "Pair": f"{names[i]} × {names[j]}",
                        "P(both over)": f"{both_over:.1%}",
                        "P(both under)": f"{both_under:.1%}",
                        "P(split)": f"{split:.1%}",
                    })
            st.dataframe(pd.DataFrame(pair_rows), use_container_width=True)

        # Scatter for first two players
        sim_df = pd.DataFrame(sims, columns=names)
        st.subheader(f"Simulated Outcomes: {names[0]} vs {names[1] if n > 1 else names[0]}")
        if n >= 2:
            fig = px.scatter(
                sim_df.sample(min(2000, n_sims)),
                x=names[0], y=names[1],
                opacity=0.3,
                labels={names[0]: f"{names[0]} (simulated)", names[1]: f"{names[1]} (simulated)"},
            )
            fig.add_vline(x=thresholds[0], line_dash="dash", line_color="#FFD700",
                          annotation_text=f"Threshold {thresholds[0]:.0f}")
            fig.add_hline(y=thresholds[1], line_dash="dash", line_color="#FF6B35",
                          annotation_text=f"Threshold {thresholds[1]:.0f}")
            fig.update_layout(plot_bgcolor="#1a1a2e", paper_bgcolor="#1a1a2e", font_color="#e0e0e0")
            st.plotly_chart(fig, use_container_width=True)

        # Correlation heatmap
        sim_corr = sim_df.corr()
        fig_heat = px.imshow(sim_corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, title="Empirical Simulation Correlation")
        fig_heat.update_layout(paper_bgcolor="#1a1a2e", font_color="#e0e0e0")
        st.plotly_chart(fig_heat, use_container_width=True)
