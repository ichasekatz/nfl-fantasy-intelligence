"""Overview page: system summary, latest results, quick stats."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl

from style import style_dataframe

_reports = _repo_root / "reports" / "generated"
_data = _repo_root / "data"


def render() -> None:
    """Render the overview page."""
    st.title("NFL Fantasy Intelligence")
    st.caption("Research-grade fantasy football forecasting engine — walk-forward out-of-sample evaluation only.")

    # ── summary metrics ──────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)

    raw_dir = _data / "raw" / "nflverse"
    n_seasons = len(list(raw_dir.glob("weekly_*.parquet"))) if raw_dir.exists() else 0
    col1.metric("Cached Seasons", n_seasons)

    full_results = _reports / "full_pipeline_results.csv"
    if full_results.exists():
        df = pl.read_csv(str(full_results))
        n_positions = df["position"].n_unique() if "position" in df.columns else 0
        col2.metric("Positions Evaluated", n_positions)
        ewm_rows = df.filter(pl.col("model") == "ewm_recent")
        if len(ewm_rows) > 0:
            avg_mae = ewm_rows["mae"].mean()
            avg_rho = ewm_rows.filter(pl.col("spearman_rho").is_not_nan())["spearman_rho"].mean() if "spearman_rho" in ewm_rows.columns else None
            col3.metric("Best Baseline MAE (avg)", f"{avg_mae:.2f}" if avg_mae else "—")
            col4.metric("Avg Spearman ρ (EWM)", f"{avg_rho:.3f}" if avg_rho else "—")
    else:
        col2.metric("Positions Evaluated", "—")
        col3.metric("Best Baseline MAE", "—")
        col4.metric("Avg Spearman ρ", "—")

    st.divider()

    # ── latest results ───────────────────────────────────────────────
    st.subheader("📊 Latest Evaluation Results")
    if full_results.exists():
        df = pl.read_csv(str(full_results))
        display = df.select([c for c in ["position", "model", "mae", "rmse", "spearman_rho", "pairwise_accuracy"] if c in df.columns])
        styled = style_dataframe(
            display.to_pandas(),
            higher_is_better=["spearman_rho", "pairwise_accuracy"],
            lower_is_better=["mae", "rmse"],
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)
    else:
        st.info("Run `scripts/run_full_pipeline.py` to generate results.")

    st.divider()

    # ── research progress ────────────────────────────────────────────
    st.subheader("🗺️ Development Roadmap")
    phases = [
        ("Phase 1", "Data Foundation", "✅", "nflverse ingestion, Parquet cache, standardization, identity registries"),
        ("Phase 2", "Baseline Forecasting", "✅", "EWM, rolling, historical mean baselines; walk-forward backtesting"),
        ("Phase 3", "Opportunity Features", "🔄", "Target share, air yards, snap%, team pass volume rolling features"),
        ("Phase 4", "Team & Matchup Context", "⏳", "Defensive strength, coaching tendency, weather, travel"),
        ("Phase 5", "Probabilistic Models", "⏳", "Quantile regression, Bayesian hierarchical, calibration"),
        ("Phase 6", "Deep Learning", "⏳", "Temporal Fusion Transformer for multi-horizon forecasting"),
        ("Phase 7", "Ensemble + API", "⏳", "Stacking ensemble, FastAPI prediction service"),
    ]
    import pandas as pd
    phase_df = pd.DataFrame(phases, columns=["Phase", "Name", "Status", "Description"])
    st.dataframe(phase_df, use_container_width=True, hide_index=True)

    st.divider()

    # ── key findings ─────────────────────────────────────────────────
    st.subheader("🔬 Key Findings")
    st.markdown("""
    - **EWM (3-game half-life) is the strongest baseline** across all positions — MAE 4.51 (WR), 4.76 (RB), 6.24 (QB), 3.41 (TE)
    - **LightGBM without opportunity features underperforms EWM** — adding target share / air yards rolling features is the next lever
    - **WR ranking correlation**: Spearman ρ = 0.513 from EWM alone over 2016–2023 (4 test seasons, 2,163 player-weeks/season)
    - **Pairwise accuracy ~67–69%** across positions — better than coin flip, baseline for ML to beat
    - **Point-in-time correctness** enforced via `available_at` timestamps and `LeakageCheckError` — no lookahead in any feature
    """)
