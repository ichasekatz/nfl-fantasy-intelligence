"""Read-only Polymarket connector for NFL prediction markets.

Polymarket uses a CLOB (central limit order book) built on Polygon.
Two API layers exist:
  1. Gamma API (metadata): https://gamma-api.polymarket.com
  2. CLOB API (prices/orderbook): https://clob.polymarket.com

Authentication:
  - Gamma API: public (no key needed for market discovery)
  - CLOB API: requires private key signature for trading;
    public endpoints (order book, prices) work without authentication.

IMPORTANT:
  - This connector is read-only (no order placement).
  - Polymarket is not available to US-based persons.
  - Data usage subject to Polymarket API terms.
  - Do not use market data as model training features
    without verifying Polymarket's current licensing terms.
  - Prices expressed as probability fractions (0.0–1.0).
  - Settlement: YES outcome pays $1 USDC per share.

Polymarket prices already express probability (a share priced at $0.65 implies
65% probability). Fee is taken from winnings when settling.
"""

from __future__ import annotations

from datetime import datetime, timezone

from loguru import logger

from nfl_intelligence.markets.base import BaseMarketConnector, MarketContract, MarketProvider, MarketQuote

_GAMMA_BASE = "https://gamma-api.polymarket.com"
_CLOB_BASE = "https://clob.polymarket.com"


class PolymarketConnector(BaseMarketConnector):
    """Read-only connector for Polymarket NFL prediction markets.

    Args:
        clob_api_key (str | None): Optional CLOB API key for authenticated endpoints.
    """

    def __init__(self, clob_api_key: str | None = None) -> None:
        """Initialize with optional CLOB credentials."""
        super().__init__(api_key=clob_api_key, base_url=_GAMMA_BASE)

    def _get(self, url: str, params: dict | None = None) -> dict | list | None:
        """HTTP GET with error handling.

        Args:
            url (str): Full URL.
            params (dict | None): Query parameters.

        Returns:
            Parsed JSON or None on error.
        """
        try:
            import httpx  # type: ignore[import]
        except ImportError:
            logger.error("httpx not installed: pip install httpx")
            return None

        try:
            response = httpx.get(url, params=params or {}, timeout=20.0)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            logger.warning("Polymarket request failed: {} | {}", url, exc)
            return None

    def search_nfl_markets(self, query: str = "") -> list[MarketContract]:
        """Search for active NFL player prop markets on Polymarket.

        Args:
            query (str): Search term for filtering.

        Returns:
            List of MarketContract objects.
        """
        # Polymarket Gamma API: search markets
        q = query or "NFL"
        data = self._get(
            f"{_GAMMA_BASE}/markets",
            params={"q": q, "active": "true", "limit": 500},
        )
        if data is None:
            return []

        markets = data if isinstance(data, list) else data.get("markets", [])
        contracts = []
        for m in markets:
            try:
                contracts.append(self._parse_market(m))
            except Exception as exc:
                logger.debug("Failed to parse Polymarket market: {}", exc)

        logger.info("Polymarket: found {} NFL markets for query={}", len(contracts), q)
        return contracts

    def _parse_market(self, raw: dict) -> MarketContract:
        """Parse one Polymarket API response into a MarketContract.

        Args:
            raw (dict): Raw gamma API response dict.

        Returns:
            MarketContract with Polymarket-specific fields.
        """
        from nfl_intelligence.markets.kalshi import (
            _extract_player_from_title,
            _extract_stat_from_title,
            _parse_threshold_from_title,
        )

        market_id = str(raw.get("id", ""))
        question = raw.get("question", "")
        description = raw.get("description", "")

        threshold, direction = _parse_threshold_from_title(question)

        end_date = None
        if raw.get("endDate"):
            try:
                end_date = datetime.fromisoformat(raw["endDate"].replace("Z", "+00:00"))
            except (ValueError, TypeError):
                pass

        return MarketContract(
            contract_id=market_id,
            provider=MarketProvider.polymarket,
            title=question,
            player_name_raw=_extract_player_from_title(question),
            stat_col_raw=_extract_stat_from_title(question),
            threshold_raw=threshold,
            direction_raw=direction,
            event_definition=description,
            game_start=end_date,
            status="open" if raw.get("active") else "closed",
            volume_usd=float(raw.get("volume", 0)),
            retrieved_at=datetime.now(timezone.utc).replace(tzinfo=None),
            raw=raw,
        )

    def get_quote(self, contract_id: str) -> MarketQuote | None:
        """Fetch current best bid/ask from Polymarket CLOB API.

        Args:
            contract_id (str): Polymarket condition_id or token_id.

        Returns:
            MarketQuote or None on failure.
        """
        # Polymarket CLOB orderbook endpoint
        data = self._get(f"{_CLOB_BASE}/book", params={"token_id": contract_id})
        if data is None:
            return None
        try:
            bids = data.get("bids", [])
            asks = data.get("asks", [])
            yes_bid = float(bids[0]["price"]) if bids else 0.0
            yes_ask = float(asks[0]["price"]) if asks else 1.0
            no_bid = round(1.0 - yes_ask, 4)
            no_ask = round(1.0 - yes_bid, 4)
            return MarketQuote(
                contract_id=contract_id,
                yes_bid=yes_bid,
                yes_ask=yes_ask,
                no_bid=no_bid,
                no_ask=no_ask,
                fee_rate=0.02,  # Polymarket ~2% fee on winnings
                retrieved_at=datetime.now(timezone.utc).replace(tzinfo=None),
            )
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Failed to parse Polymarket orderbook for {}: {}", contract_id, exc)
            return None
