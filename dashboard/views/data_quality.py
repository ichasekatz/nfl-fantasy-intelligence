"""Data quality and coverage overview."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl

from style import style_dataframe


def render() -> None:
    """Render data quality and coverage page."""
    st.title("🗄️ Data Quality")
    st.caption("Cached data inventory and coverage statistics.")

    sys.path.insert(0, str(_repo_root / "src"))

    # ── cached parquet files ──────────────────────────────────────────
    st.subheader("Cached Parquet Files")
    raw_dir = _repo_root / "data" / "raw" / "nflverse"
    if raw_dir.exists():
        files = sorted(raw_dir.glob("*.parquet"))
        rows = []
        for f in files:
            size_mb = f.stat().st_size / 1024 / 1024
            rows.append({"File": f.name, "Size (MB)": round(size_mb, 2)})
        if rows:
            import pandas as pd
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            total_mb = sum(r["Size (MB)"] for r in rows)
            col1, col2 = st.columns(2)
            col1.metric("Cached Files", len(rows))
            col2.metric("Total Size (MB)", f"{total_mb:.1f}")
        else:
            st.info("No cached parquet files. Run ingestion first.")
    else:
        st.warning("Data directory not found.")

    st.divider()

    # ── coverage by season ───────────────────────────────────────────
    st.subheader("Coverage by Season")
    try:
        from nfl_intelligence.ingestion import NflverseIngester, NflverseStandardizer
        data_root = _repo_root / "data"
        ingester = NflverseIngester(data_root=data_root)
        std = NflverseStandardizer()

        seasons = st.session_state.get("sel_seasons", (2020, 2023))
        all_seasons = list(range(seasons[0], seasons[1] + 1))

        with st.spinner("Loading coverage stats..."):
            raw = ingester.fetch_weekly_stats(all_seasons)
            df = std.standardize_weekly_stats(raw)

        coverage = (
            df.group_by(["season", "position"])
            .agg([
                pl.len().alias("player_weeks"),
                pl.col("gsis_id").n_unique().alias("unique_players"),
                pl.col("fantasy_points_hppr").is_null().sum().alias("null_scores"),
            ])
            .sort(["season", "position"])
        )
        styled = style_dataframe(
            coverage.to_pandas(),
            higher_is_better=["player_weeks", "unique_players"],
            lower_is_better=["null_scores"],
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)

    except Exception as exc:
        st.error(f"Coverage load failed: {exc}")

    st.divider()

    # ── null rates ───────────────────────────────────────────────────
    st.subheader("Column Null Rates (sample season)")
    try:
        sample = NflverseIngester(data_root=_repo_root / "data").fetch_weekly_stats([2023])
        sample_std = NflverseStandardizer().standardize_weekly_stats(sample)

        import pandas as pd
        null_rates = pd.DataFrame({
            "column": sample_std.columns,
            "null_pct": [(sample_std[c].null_count() / len(sample_std) * 100) for c in sample_std.columns],
        }).sort_values("null_pct", ascending=False).head(20)
        styled_null = style_dataframe(null_rates, lower_is_better=["null_pct"])
        st.dataframe(styled_null, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Null rate computation failed: {exc}")
