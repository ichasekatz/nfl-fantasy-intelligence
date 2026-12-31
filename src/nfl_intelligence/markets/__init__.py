from nfl_intelligence.markets.base import MarketContract, MarketProvider, MarketQuote
from nfl_intelligence.markets.discrepancy import DiscrepancyResult, compute_discrepancy, rank_discrepancies
from nfl_intelligence.markets.kalshi import KalshiConnector
from nfl_intelligence.markets.matching import MarketMatchingEngine, MatchedContract
from nfl_intelligence.markets.paper_trading import PaperBet, PaperTradingSimulator
from nfl_intelligence.markets.polymarket import PolymarketConnector

__all__ = [
    "DiscrepancyResult",
    "KalshiConnector",
    "MarketContract",
    "MarketMatchingEngine",
    "MarketProvider",
    "MarketQuote",
    "MatchedContract",
    "PaperBet",
    "PaperTradingSimulator",
    "PolymarketConnector",
    "compute_discrepancy",
    "rank_discrepancies",
]
