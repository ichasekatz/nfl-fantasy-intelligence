"""Data source inventory and integration status."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import pandas as pd

from style import style_dataframe


def render() -> None:
    """Render data source inventory page."""
    st.title("📋 Data Sources")
    st.caption("All 10 data sources investigated for this engine. Priority 1 = implemented, 4 = future.")

    try:
        from nfl_intelligence.ingestion.data_source_inventory import data_source_inventory

        rows = []
        for src in data_source_inventory:
            rows.append({
                "Priority": src.priority,
                "Name": src.name,
                "Provider": src.provider,
                "Seasons": src.season_range,
                "Granularity": src.granularity,
                "Free": "✓" if src.is_free else "✗",
                "API Key": "Required" if src.requires_api_key else "No",
                "Status": src.integration_status,
                "Description": src.description,
            })

        inv_df = pd.DataFrame(rows).sort_values("Priority")

        # Status color coding
        def _status_color(val: str) -> str:
            if val == "verified":
                return "background-color: #1a3a1a; color: #4CAF50"
            if val == "partially_verified":
                return "background-color: #2a2a0a; color: #FFC107"
            return "background-color: #2a1a1a; color: #9E9E9E"

        styled = inv_df.drop(columns=["Description"]).style.applymap(_status_color, subset=["Status"])
        st.dataframe(styled, use_container_width=True, hide_index=True)

        st.divider()

        # Detail cards per source
        st.subheader("Source Details")
        for src in data_source_inventory:
            with st.expander(f"{'✅' if src.integration_status == 'verified' else '🟡' if src.integration_status == 'partially_verified' else '⏳'} {src.name} (Priority {src.priority})"):
                col1, col2, col3 = st.columns(3)
                col1.metric("Provider", src.provider)
                col2.metric("Seasons", src.season_range)
                col3.metric("Free", "Yes" if src.is_free else "No (API Key)")
                st.write(f"**Granularity:** {src.granularity}")
                st.write(f"**Description:** {src.description}")
                st.write(f"**Integration status:** `{src.integration_status}`")
                if src.url:
                    st.write(f"**URL:** {src.url}")
                if src.publication_lag_hours:
                    st.write(f"**Publication lag:** {src.publication_lag_hours}h (after game)")

    except Exception as exc:
        st.error(f"Failed to load inventory: {exc}")
        import traceback
        st.code(traceback.format_exc())
