"""Read-only Kalshi market data connector.

Kalshi is a CFTC-regulated prediction market exchange.
API: https://trading.kalshi.com/trade-api/v2/

Authentication: API key (required for most endpoints).
Rate limits: consult current Kalshi documentation.

IMPORTANT:
  - This connector is read-only (no order placement).
  - Data usage is subject to Kalshi's API terms of service.
  - Market data must NOT be used as model training features
    without verifying Kalshi's current licensing terms.
  - Kalshi charges fees (default ~7% of profit) — always use
    ask prices for expected-value calculations, not midpoints.

Settlement: Kalshi contracts settle at $1.00 for YES outcome.
  A contract priced at $0.60 YES represents the market's implied
  probability of ~60% (before fees).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from loguru import logger

from nfl_intelligence.markets.base import BaseMarketConnector, MarketContract, MarketProvider, MarketQuote

_KALSHI_BASE = "https://trading.kalshi.com/trade-api/v2"
_NFL_SERIES_PREFIXES = ["NFLPI", "NFL", "NFLQB", "NFLRB", "NFLWR", "NFLTE"]


class KalshiConnector(BaseMarketConnector):
    """Read-only connector for Kalshi NFL prediction markets.

    Args:
        api_key (str | None): Kalshi API key (Bearer token).
            Required for most endpoints. If None, only public
            endpoints are attempted.
    """

    def __init__(self, api_key: str | None = None) -> None:
        """Initialize with optional API key."""
        super().__init__(api_key=api_key, base_url=_KALSHI_BASE)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _get(self, endpoint: str, params: dict | None = None) -> dict | None:
        """HTTP GET with error handling.

        Args:
            endpoint (str): Path after base_url.
            params (dict | None): Query parameters.

        Returns:
            Parsed JSON dict or None on error.
        """
        try:
            import httpx  # type: ignore[import]
        except ImportError:
            logger.error("httpx not installed: pip install httpx")
            return None

        url = f"{self.base_url}{endpoint}"
        try:
            response = httpx.get(url, headers=self._headers(), params=params or {}, timeout=15.0)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            logger.warning("Kalshi API {} → {}", url, exc.response.status_code)
            return None
        except Exception as exc:
            logger.warning("Kalshi request failed: {}", exc)
            return None

    def search_nfl_markets(self, query: str = "") -> list[MarketContract]:
        """Search for active NFL player prop markets on Kalshi.

        Args:
            query (str): Optional search string to narrow results.

        Returns:
            List of MarketContract objects for NFL player props.
        """
        contracts: list[MarketContract] = []
        # Kalshi series-based filtering: each NFL series has a ticker prefix
        for prefix in _NFL_SERIES_PREFIXES:
            data = self._get("/markets", params={
                "series_ticker": prefix,
                "status": "open",
                "limit": 200,
            })
            if data is None:
                continue
            for market in data.get("markets", []):
                try:
                    contracts.append(self._parse_market(market))
                except Exception as exc:
                    logger.debug("Failed to parse Kalshi market: {}", exc)
        logger.info("Kalshi: found {} NFL markets", len(contracts))
        return contracts

    def _parse_market(self, raw: dict) -> MarketContract:
        """Parse one Kalshi market API response into a MarketContract.

        Args:
            raw (dict): Raw API response dict for one market.

        Returns:
            MarketContract with Kalshi-specific fields.
        """
        ticker = raw.get("ticker", "")
        title = raw.get("title", "")
        subtitle = raw.get("subtitle", "")
        event_definition = raw.get("rules_primary", "") or subtitle

        # Try to extract threshold from title (e.g., "Patrick Mahomes 299.5+ Pass Yds")
        threshold, direction = _parse_threshold_from_title(title)

        game_start = None
        close_time = raw.get("close_time")
        if close_time:
            try:
                game_start = datetime.fromisoformat(close_time.replace("Z", "+00:00"))
            except (ValueError, TypeError):
                pass

        return MarketContract(
            contract_id=ticker,
            provider=MarketProvider.kalshi,
            title=title,
            player_name_raw=_extract_player_from_title(title),
            stat_col_raw=_extract_stat_from_title(title),
            threshold_raw=threshold,
            direction_raw=direction,
            event_definition=event_definition,
            game_start=game_start,
            status=raw.get("status", "open"),
            volume_usd=float(raw.get("volume", 0)) / 100,  # Kalshi uses cents
            open_interest=float(raw.get("open_interest", 0)) / 100,
            retrieved_at=datetime.now(timezone.utc).replace(tzinfo=None),
            raw=raw,
        )

    def get_quote(self, contract_id: str) -> MarketQuote | None:
        """Fetch current best bid/ask for a Kalshi contract.

        Args:
            contract_id (str): Kalshi market ticker.

        Returns:
            MarketQuote with yes/no bid/ask, or None on failure.
        """
        data = self._get(f"/markets/{contract_id}/orderbook")
        if data is None:
            return None
        try:
            ob = data.get("orderbook", {})
            yes_bids = ob.get("yes", [])
            no_bids = ob.get("no", [])
            yes_bid = yes_bids[0][0] / 100 if yes_bids else 0.0
            yes_ask = (1.0 - no_bids[0][0] / 100) if no_bids else 1.0
            no_bid = no_bids[0][0] / 100 if no_bids else 0.0
            no_ask = (1.0 - yes_bids[0][0] / 100) if yes_bids else 1.0
            return MarketQuote(
                contract_id=contract_id,
                yes_bid=yes_bid,
                yes_ask=yes_ask,
                no_bid=no_bid,
                no_ask=no_ask,
                fee_rate=0.07,
                retrieved_at=datetime.now(timezone.utc).replace(tzinfo=None),
            )
        except (IndexError, KeyError, TypeError) as exc:
            logger.warning("Failed to parse Kalshi orderbook for {}: {}", contract_id, exc)
            return None


def _parse_threshold_from_title(title: str) -> tuple[float | None, str]:
    """Extract numeric threshold and over/under direction from a title string.

    Args:
        title (str): Market title e.g. "Patrick Mahomes 299.5+ Pass Yds".

    Returns:
        Tuple of (threshold, direction) where direction is "over" or "under".
    """
    import re
    # Pattern: "249.5+" or "249.5 or more" → over; "249.5-" or "under 249.5" → under
    over_match = re.search(r"([\d]+\.?\d*)\+", title)
    under_match = re.search(r"[Uu]nder\s+([\d]+\.?\d*)", title)
    if over_match:
        return float(over_match.group(1)), "over"
    if under_match:
        return float(under_match.group(1)), "under"
    # Try bare number with "over" keyword
    kw_match = re.search(r"[Oo]ver\s+([\d]+\.?\d*)", title)
    if kw_match:
        return float(kw_match.group(1)), "over"
    return None, "over"


def _extract_player_from_title(title: str) -> str:
    """Heuristic: take first two capitalized words as player name.

    Args:
        title (str): Market title.

    Returns:
        Best-guess player name string.
    """
    import re
    words = title.split()
    name_parts = []
    for w in words:
        if w and w[0].isupper() and len(w) > 1 and not any(c.isdigit() for c in w):
            name_parts.append(w)
        elif name_parts:
            break
    return " ".join(name_parts[:3])


def _extract_stat_from_title(title: str) -> str:
    """Heuristic: identify stat category from title keywords.

    Args:
        title (str): Market title.

    Returns:
        Canonical stat string or empty string.
    """
    title_lower = title.lower()
    if "pass" in title_lower and ("yard" in title_lower or " yds" in title_lower):
        return "passing_yards"
    if "rush" in title_lower and ("yard" in title_lower or " yds" in title_lower):
        return "rushing_yards"
    if ("receiv" in title_lower or "rec" in title_lower) and ("yard" in title_lower or " yds" in title_lower):
        return "receiving_yards"
    if "reception" in title_lower or "catch" in title_lower or "rec" in title_lower:
        return "receptions"
    if "touchdown" in title_lower or " td" in title_lower:
        return "total_tds"
    if "interception" in title_lower:
        return "interceptions"
    if "attempt" in title_lower:
        return "passing_attempts"
    return ""
