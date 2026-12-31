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
        # Show best model (ensemble) metrics
        ens_rows = df.filter(pl.col("model") == "ensemble_ewm_lgbm")
        ewm_rows = df.filter(pl.col("model") == "ewm_recent")
        best_rows = ens_rows if len(ens_rows) > 0 else ewm_rows
        if len(best_rows) > 0:
            avg_mae = best_rows["mae"].mean()
            rho_col = best_rows.filter(pl.col("spearman_rho").is_not_nan()) if "spearman_rho" in best_rows.columns else pl.DataFrame()
            avg_rho = rho_col["spearman_rho"].mean() if len(rho_col) > 0 else None
            model_label = "Ensemble" if len(ens_rows) > 0 else "EWM"
            col3.metric(f"Best Model MAE ({model_label})", f"{avg_mae:.2f}" if avg_mae else "—")
            col4.metric(f"Avg Spearman ρ ({model_label})", f"{avg_rho:.3f}" if avg_rho else "—")
    else:
        col2.metric("Positions Evaluated", "—")
        col3.metric("Best Model MAE", "—")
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
        ("Phase 3", "Opportunity Features", "✅", "Target share, air yards rolling features; LightGBM beats EWM on ranking"),
        ("Phase 4", "Team & Matchup Context", "✅", "Opponent defensive strength + schedule context (rest, home/away, spread, weather)"),
        ("Phase 5", "Ensemble Model", "✅", "NNLS-optimized EWM+LightGBM ensemble wins all positions; calibration module"),
        ("Phase 6", "Probabilistic Intervals", "🔄", "Quantile p10/p90 intervals; 65-71% coverage (target 80%); recalibration needed"),
        ("Phase 7", "Deep Learning", "⏳", "Temporal Fusion Transformer for multi-horizon forecasting"),
        ("Phase 8", "FastAPI Production Service", "⏳", "Live prediction API, model serving, caching"),
    ]
    import pandas as pd
    phase_df = pd.DataFrame(phases, columns=["Phase", "Name", "Status", "Description"])
    st.dataframe(phase_df, use_container_width=True, hide_index=True)

    st.divider()

    # ── key findings ─────────────────────────────────────────────────
    st.subheader("🔬 Key Findings")
    st.markdown("""
    - **Ensemble (EWM + LightGBM) wins all positions** — MAE: WR 4.479, RB 4.735, QB 6.095, TE 3.357
    - **Opportunity features** (target share, air yards rolling L3/L5) + **schedule context** (rest days, home/away, spread, weather)
      both improve LightGBM beyond EWM on ranking metrics (Spearman ρ, pairwise accuracy)
    - **NNLS weight optimization on validation set** — ensemble weights tuned per season to best combine EWM stability with LightGBM power
    - **Spearman ρ**: WR 0.530, RB 0.579, QB 0.533, TE 0.477 (ensemble, 2016–2023, walk-forward)
    - **Pairwise accuracy**: WR 68.6%, RB 70.3%, QB 68.6%, TE 66.7%
    - **80% prediction intervals**: 65–71% actual coverage (target 80%) — zero-inflated distribution and bench players cause undercoverage
    - **Point-in-time correctness** enforced via `available_at` timestamps and `LeakageCheckError` — no lookahead in any feature
    """)
