"""Base abstractions for prediction market data connectors.

All market connectors are read-only research tools.
No real-money order execution is implemented or intended.

Each provider returns:
  - MarketContract: metadata about one tradeable contract
  - MarketQuote: current bid/ask prices (not midpoints)

The separation between Contract (definition) and Quote (price) is intentional.
Settlement rules and event definitions must be validated separately from prices.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class MarketProvider(str, Enum):
    """Supported prediction market providers."""

    kalshi = "kalshi"
    polymarket = "polymarket"
    sportsbook = "sportsbook"
    unknown = "unknown"


@dataclass
class MarketContract:
    """Metadata for one tradeable prediction market contract.

    Args:
        contract_id (str): Provider-specific contract identifier.
        provider (MarketProvider): Data source.
        title (str): Human-readable market title.
        player_name_raw (str): Player name as it appears in the market.
        stat_col_raw (str): Stat description as appears in the market.
        threshold_raw (float | None): Threshold value as stated in market.
        direction_raw (str): "over" / "under" / "at_least" etc. as stated.
        event_definition (str): Full settlement rule text.
        game_start (datetime | None): Scheduled game start (UTC).
        status (str): "open" / "closed" / "settled".
        volume_usd (float | None): Trading volume in USD.
        open_interest (float | None): Open interest.
        retrieved_at (datetime): When this record was fetched.
        raw (dict): Full provider response for archival.
    """

    contract_id: str
    provider: MarketProvider
    title: str
    player_name_raw: str = ""
    stat_col_raw: str = ""
    threshold_raw: float | None = None
    direction_raw: str = "over"
    event_definition: str = ""
    game_start: datetime | None = None
    status: str = "open"
    volume_usd: float | None = None
    open_interest: float | None = None
    retrieved_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    raw: dict = field(default_factory=dict)


@dataclass
class MarketQuote:
    """Current best bid/ask for a contract.

    Important: use YES ask (cost to buy YES) as the executable price
    for a YES position, not the midpoint. The spread matters.

    Args:
        contract_id (str): Matches MarketContract.contract_id.
        yes_bid (float): Best bid for YES (highest someone will pay).
        yes_ask (float): Best ask for YES (lowest seller will accept).
        no_bid (float): Best bid for NO.
        no_ask (float): Best ask for NO.
        last_price (float | None): Most recent trade price.
        volume_24h (float | None): 24-hour trading volume.
        liquidity (float | None): Total depth in top of book (USD).
        fee_rate (float): Platform fee as a fraction (e.g., 0.07 = 7%).
        retrieved_at (datetime): Quote timestamp — critical for staleness checks.
    """

    contract_id: str
    yes_bid: float
    yes_ask: float
    no_bid: float
    no_ask: float
    last_price: float | None = None
    volume_24h: float | None = None
    liquidity: float | None = None
    fee_rate: float = 0.07  # Kalshi default 7% fee
    retrieved_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    @property
    def midpoint(self) -> float:
        """(yes_bid + yes_ask) / 2. Do not use as executable price."""
        return (self.yes_bid + self.yes_ask) / 2

    def implied_probability_yes_buy(self) -> float:
        """Break-even probability for buying YES at ask price.

        A YES trade breaks even if P(outcome) >= yes_ask / (1 - fee_rate).
        """
        return self.yes_ask / max(1 - self.fee_rate, 0.01)

    def implied_probability_no_buy(self) -> float:
        """Break-even probability for buying NO (shorting YES) at bid.

        Buying NO at no_ask breaks even if P(NO) >= no_ask / (1 - fee_rate).
        """
        return self.no_ask / max(1 - self.fee_rate, 0.01)


class BaseMarketConnector(ABC):
    """Abstract base for all market data connectors.

    All connectors are read-only. No order placement.

    Args:
        api_key (str | None): Authentication token when required.
        base_url (str): API base URL.
    """

    def __init__(self, api_key: str | None = None, base_url: str = "") -> None:
        """Initialize connector."""
        self.api_key = api_key
        self.base_url = base_url

    @abstractmethod
    def search_nfl_markets(self, query: str = "") -> list[MarketContract]:
        """Search for active NFL player prop markets.

        Args:
            query (str): Optional search string.

        Returns:
            List of MarketContract objects.
        """

    @abstractmethod
    def get_quote(self, contract_id: str) -> MarketQuote | None:
        """Fetch current best bid/ask for a contract.

        Args:
            contract_id (str): Contract identifier.

        Returns:
            MarketQuote or None if unavailable.
        """
