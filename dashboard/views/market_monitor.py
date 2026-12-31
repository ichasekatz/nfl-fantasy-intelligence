"""Market Research Monitor dashboard view.

Shows live NFL prediction market opportunities by comparing model probabilities
against executable market prices. Requires Kalshi or Polymarket API keys.

DISCLAIMER: For research purposes only. Not investment advice.
Positive theoretical edge does not guarantee profit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_repo_root = Path(__file__).parents[2]
sys.path.insert(0, str(_repo_root / "src"))

import polars as pl

from style import inject_css, style_dataframe


def render() -> None:
    """Render market research monitor page."""
    inject_css()
    st.title("📈 Market Research Monitor")
    st.caption(
        "Read-only research tool. Compares NFL model probabilities against executable "
        "Kalshi/Polymarket prices. **Not investment advice. For research only.**"
    )

    st.warning(
        "⚠️ Market data requires API keys. Configure via `.env` file: "
        "`KALSHI_API_KEY=...` and/or `POLYMARKET_CLOB_KEY=...`",
        icon="🔑",
    )

    # ── API key status ───────────────────────────────────────────────
    import os
    kalshi_key = os.getenv("KALSHI_API_KEY")
    poly_key = os.getenv("POLYMARKET_CLOB_KEY")

    col1, col2 = st.columns(2)
    col1.metric("Kalshi API Key", "✅ Configured" if kalshi_key else "❌ Missing")
    col2.metric("Polymarket Key", "✅ Configured" if poly_key else "❌ Not required (public)")

    st.divider()

    # ── market discovery ─────────────────────────────────────────────
    provider = st.selectbox("Market Provider", ["Kalshi", "Polymarket"])
    query = st.text_input("Search Query", value="NFL")

    if st.button("🔍 Fetch Markets"):
        with st.spinner("Fetching markets..."):
            try:
                if provider == "Kalshi":
                    from nfl_intelligence.markets.kalshi import KalshiConnector
                    connector = KalshiConnector(api_key=kalshi_key)
                else:
                    from nfl_intelligence.markets.polymarket import PolymarketConnector
                    connector = PolymarketConnector()

                contracts = connector.search_nfl_markets(query=query)

                if not contracts:
                    st.warning("No markets found. Check API key and query.")
                else:
                    rows = [{
                        "Contract ID": c.contract_id,
                        "Title": c.title,
                        "Player": c.player_name_raw,
                        "Stat": c.stat_col_raw,
                        "Threshold": c.threshold_raw,
                        "Direction": c.direction_raw,
                        "Volume USD": c.volume_usd,
                        "Status": c.status,
                    } for c in contracts[:100]]
                    df = pl.DataFrame(rows)
                    st.metric("Markets Found", len(contracts))
                    st.dataframe(
                        style_dataframe(df.to_pandas()),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.session_state["_market_contracts"] = contracts
            except Exception as exc:
                st.error(f"Error fetching markets: {exc}")

    st.divider()

    # ── market matching ──────────────────────────────────────────────
    st.subheader("🔗 Market-to-Player Matching")
    st.markdown("""
    The matching engine maps market contract titles to canonical NFL player-stat
    identifiers. Contracts with **confidence < 0.6** are flagged for review.

    *Note: Run market fetch above first, then click Match.*
    """)

    if "_market_contracts" in st.session_state:
        if st.button("Match Contracts to Players"):
            from nfl_intelligence.markets.matching import MarketMatchingEngine
            engine = MarketMatchingEngine()
            matched = engine.match_all(st.session_state["_market_contracts"])
            rows = [{
                "Contract ID": m.contract.contract_id,
                "Player (Matched)": m.player_name_matched,
                "Stat": m.stat_col,
                "Threshold": m.threshold,
                "Direction": m.direction,
                "Confidence": f"{m.confidence:.2f}",
                "Flag": m.flag or "✅",
            } for m in matched]
            df = pl.DataFrame(rows)
            st.dataframe(df.to_pandas(), use_container_width=True, hide_index=True)

    st.divider()

    # ── methodology ──────────────────────────────────────────────────
    with st.expander("📖 Methodology"):
        st.markdown("""
        **Edge calculation (buying YES):**

        ```
        cost = YES ask price (not midpoint)
        breakeven_prob = cost / (1 - fee_rate)
        edge = P_model - breakeven_prob
        gross_ev = P_model - cost
        net_ev = gross_ev - fee_rate * P_model
        conservative_edge = edge - 1.96 * model_std
        ```

        A signal requires: `net_ev > 0` AND `conservative_edge > 0`.

        **Kalshi:** Contracts settle at $1.00 per share. Fee ~7% of profit.
        **Polymarket:** Contracts settle at $1.00 USDC. Fee ~2% of winnings.

        **Data not used for model training** unless licensing permits.
        """)
