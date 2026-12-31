"""NFL Fantasy Intelligence Dashboard.

Matches the Bigwell's Leaguern Analytics dark theme and sidebar nav pattern.

Run:
    uv run streamlit run dashboard/app.py
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(_repo_root / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from style import inject_css

st.set_page_config(
    page_title="NFL Fantasy Intelligence",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

pages = {
    # ── Overview ──────────────────────────────────────────────────────
    "🏠 Overview": "overview",
    # ── Model Performance ─────────────────────────────────────────────
    "📊 Model Performance": "model_performance",
    "🔬 Feature Analysis": "feature_analysis",
    "🏆 Leaderboards": "leaderboards",
    # ── Players ───────────────────────────────────────────────────────
    "🏈 Player Projections": "player_projections",
    "📈 Player Trends": "player_trends",
    # ── Evaluation ────────────────────────────────────────────────────
    "🔄 Backtesting": "backtesting",
    "📐 Calibration": "calibration",
    # ── Predictability ────────────────────────────────────────────────
    "🎯 Predictability Lab": "predictability",
    "🎲 Threshold Calculator": "threshold_calculator",
    "🎰 Prob Distribution Explorer": "probability_distribution",
    "📜 Prediction History": "prediction_history",
    # ── Simulation ────────────────────────────────────────────────────
    "🎲 Game Simulation": "game_simulation",
    "🔗 Correlated Events": "correlated_events",
    # ── Market Research ───────────────────────────────────────────────
    "📈 Market Monitor": "market_monitor",
    "⚔️ Model vs Market": "model_vs_market",
    # ── Player Research ───────────────────────────────────────────────
    "🔎 Player Stat Explorer": "player_stat_explorer",
    # ── Data ──────────────────────────────────────────────────────────
    "🗄️ Data Quality": "data_quality",
    "📋 Data Sources": "data_sources",
}

with st.sidebar:
    st.title("🏈 NFL Intelligence")
    st.caption("Fantasy Forecasting Engine")
    st.divider()

    sel_position = st.multiselect(
        "Positions",
        ["QB", "RB", "WR", "TE"],
        default=["WR"],
        help="Filter views to selected positions.",
    )
    st.session_state["sel_positions"] = sel_position

    sel_seasons = st.select_slider(
        "Season range",
        options=list(range(2016, 2024)),
        value=(2016, 2023),
        help="Restrict analysis to these seasons.",
    )
    st.session_state["sel_seasons"] = sel_seasons

    sel_format = st.selectbox(
        "Scoring format",
        ["Half-PPR", "Standard", "Full-PPR"],
        index=0,
    )
    st.session_state["sel_format"] = sel_format

    st.divider()
    selected = st.radio("Navigate", list(pages.keys()), label_visibility="collapsed")
    st.divider()

    st.caption("Data: nflverse/nfl_data_py (MIT) · 2016–2024")

page_key = pages[selected]

try:
    mod = importlib.import_module(f"views.{page_key}")
    mod.render()
except ModuleNotFoundError:
    st.info(f"Page **{selected}** is not yet implemented. Check back soon.")
