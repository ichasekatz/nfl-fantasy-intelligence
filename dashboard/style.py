"""Shared CSS injection — matches Bigwell's Leaguern Analytics dark theme."""

from __future__ import annotations

import streamlit as st


def inject_css() -> None:
    """Inject global CSS styles matching the fantasy analytics dashboard."""
    st.markdown("""
    <style>
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1A1F2E 0%, #252B3B 100%);
        border: 1px solid #2D3550;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.4);
    }
    div[data-testid="metric-container"] label {
        font-size: 0.75rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #8892A4 !important;
    }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
        color: #FF6B35 !important;
    }
    h1 {
        font-weight: 800 !important;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #FF6B35, #FF9A5C);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    h2, h3 {
        font-weight: 700 !important;
        color: #E8EAF0 !important;
    }
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        border-bottom: 3px solid #FF6B35 !important;
    }
    div[data-testid="stDataFrame"] {
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #2D3550;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1117 0%, #161B27 100%);
        border-right: 1px solid #2D3550;
    }
    hr {
        border-color: #2D3550 !important;
        margin: 1.5rem 0 !important;
    }
    details summary {
        font-weight: 600;
    }
    .stApp > header {
        background: transparent;
    }
    div[data-testid="stSelectbox"] > div > div {
        border-color: #2D3550 !important;
    }
    .stAlert {
        border-radius: 8px;
    }
    </style>
    """, unsafe_allow_html=True)


def style_dataframe(df, higher_is_better: list[str] | None = None, lower_is_better: list[str] | None = None):
    """Apply conditional gradient formatting to a DataFrame.

    Args:
        df: Pandas DataFrame.
        higher_is_better (list[str] | None): Columns where green = high value.
        lower_is_better (list[str] | None): Columns where green = low value.

    Returns:
        Pandas Styler object.
    """
    styler = df.style
    hib = higher_is_better or []
    lib = lower_is_better or []
    num_cols = df.select_dtypes(include="number").columns.tolist()

    for col in hib:
        if col in num_cols:
            styler = styler.background_gradient(subset=[col], cmap="YlGn")
    for col in lib:
        if col in num_cols:
            styler = styler.background_gradient(subset=[col], cmap="YlGn_r")

    fmt_cols = [c for c in num_cols if c not in {"season", "week", "n_train", "n_test", "priority"}]
    if fmt_cols:
        styler = styler.format({c: "{:.3f}" for c in fmt_cols})

    return styler
