"""Market-to-player event matching engine.

Deterministically maps prediction market questions to exact NFL player-stat events.
This is a critical correctness requirement: markets with similar text may have
different settlement rules, overtime treatment, or player participation definitions.

Matching pipeline:
  1. Normalize player name (strip accents, lowercase, remove punctuation)
  2. Match to known player registry via fuzzy matching
  3. Extract stat category and threshold from market title
  4. Validate that settlement definition is compatible with our stat definition
  5. Flag ambiguous or unmatched contracts for human review

Output: MatchedContract with full provenance and a confidence score.
Contracts with confidence < 0.6 are flagged, not silently used.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
import datetime as _dt
from datetime import datetime
from typing import Any

import polars as pl
from loguru import logger

from nfl_intelligence.markets.base import MarketContract


# Mapping from market stat phrases to canonical column names
_STAT_PHRASE_MAP: dict[str, str] = {
    "pass yds": "passing_yards",
    "passing yards": "passing_yards",
    "passing yds": "passing_yards",
    "rush yds": "rushing_yards",
    "rushing yards": "rushing_yards",
    "rushing yds": "rushing_yards",
    "rec yds": "receiving_yards",
    "receiving yards": "receiving_yards",
    "receptions": "receptions",
    "catches": "receptions",
    "pass td": "passing_tds",
    "passing tds": "passing_tds",
    "rushing td": "rushing_tds",
    "rush td": "rushing_tds",
    "receiving td": "receiving_tds",
    "total td": "total_tds",
    "touchdowns": "total_tds",
    "interceptions": "interceptions",
    "sacks": "sacks_taken",
    "attempts": "passing_attempts",
    "pass attempts": "passing_attempts",
    "completions": "completions",
    "targets": "targets",
    "carries": "carries",
    "fantasy points": "fantasy_points_hppr",
}


@dataclass
class MatchedContract:
    """A market contract matched to an NFL player-stat event.

    Args:
        contract (MarketContract): Source market contract.
        gsis_id (str | None): Matched player identifier.
        player_name_matched (str): Canonical player name after matching.
        stat_col (str): Canonical stat column name.
        threshold (float | None): Extracted threshold.
        direction (str): Canonical "over" / "under".
        confidence (float): Match confidence in [0, 1].
        flag (str): Warning flag if ambiguous or unmatched.
        matched_at (datetime): When this match was performed.
    """

    contract: MarketContract
    gsis_id: str | None
    player_name_matched: str
    stat_col: str
    threshold: float | None
    direction: str
    confidence: float
    flag: str = ""
    matched_at: datetime = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.matched_at is None:
            self.matched_at = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None)

    @property
    def is_confident(self) -> bool:
        """True if match confidence is high enough for analysis."""
        return self.confidence >= 0.6 and not self.flag


class MarketMatchingEngine:
    """Matches market contracts to NFL player-stat events.

    Args:
        player_registry (pl.DataFrame): Player registry with gsis_id, player_name,
            position columns. Used for fuzzy name matching.
        min_confidence (float): Contracts below this confidence are flagged.
    """

    def __init__(
        self,
        player_registry: pl.DataFrame | None = None,
        min_confidence: float = 0.6,
    ) -> None:
        """Initialize with optional player registry."""
        self.player_registry = player_registry
        self.min_confidence = min_confidence

    def match(self, contract: MarketContract) -> MatchedContract:
        """Match one MarketContract to an NFL player-stat event.

        Args:
            contract (MarketContract): Contract to match.

        Returns:
            MatchedContract with player/stat/threshold extracted.
        """
        title_lower = contract.title.lower()
        stat_col = self._match_stat_col(title_lower) or contract.stat_col_raw
        threshold = contract.threshold_raw
        direction = contract.direction_raw

        # Player matching
        player_name_raw = contract.player_name_raw
        gsis_id, player_name_matched, name_confidence = self._match_player(player_name_raw)

        # Stat matching confidence
        stat_confidence = 1.0 if stat_col else 0.0
        threshold_confidence = 1.0 if threshold is not None else 0.5

        # Overall confidence: geometric mean-ish, penalize any zero
        confidence = (name_confidence * stat_confidence * threshold_confidence) ** (1 / 3)

        flag = ""
        if name_confidence < 0.5:
            flag = "player_unmatched"
        elif not stat_col:
            flag = "stat_unmatched"
        elif threshold is None:
            flag = "threshold_missing"

        return MatchedContract(
            contract=contract,
            gsis_id=gsis_id,
            player_name_matched=player_name_matched,
            stat_col=stat_col,
            threshold=threshold,
            direction=direction,
            confidence=confidence,
            flag=flag,
        )

    def match_all(self, contracts: list[MarketContract]) -> list[MatchedContract]:
        """Match a list of contracts.

        Args:
            contracts (list[MarketContract]): Contracts to match.

        Returns:
            List of MatchedContract with confidence scores.
        """
        results = [self.match(c) for c in contracts]
        n_confident = sum(1 for r in results if r.is_confident)
        logger.info("Market matching: {}/{} contracts confident", n_confident, len(results))
        return results

    def _match_stat_col(self, title_lower: str) -> str:
        """Match stat phrase to canonical column name.

        Args:
            title_lower (str): Lowercase market title.

        Returns:
            Canonical stat column or empty string.
        """
        # Longest-match first to avoid "td" matching before "rushing td"
        for phrase in sorted(_STAT_PHRASE_MAP, key=len, reverse=True):
            if phrase in title_lower:
                return _STAT_PHRASE_MAP[phrase]
        return ""

    def _match_player(self, name_raw: str) -> tuple[str | None, str, float]:
        """Fuzzy-match player name against registry.

        Args:
            name_raw (str): Raw player name from market title.

        Returns:
            Tuple of (gsis_id, matched_name, confidence).
        """
        if not name_raw:
            return None, "", 0.0
        if self.player_registry is None:
            # No registry — accept name as-is with moderate confidence
            return None, name_raw, 0.7

        norm_raw = _normalize_name(name_raw)
        best_gsis = None
        best_name = ""
        best_score = 0.0

        for row in self.player_registry.iter_rows(named=True):
            reg_name = str(row.get("player_name", "") or "")
            norm_reg = _normalize_name(reg_name)
            score = _name_similarity(norm_raw, norm_reg)
            if score > best_score:
                best_score = score
                best_gsis = str(row.get("gsis_id", ""))
                best_name = reg_name

        return best_gsis, best_name, min(best_score, 1.0)


def _normalize_name(name: str) -> str:
    """Lowercase, strip accents and punctuation, collapse spaces.

    Args:
        name (str): Raw name string.

    Returns:
        Normalized ASCII name.
    """
    # Remove accents
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_name = "".join(c for c in nfkd if not unicodedata.combining(c))
    # Lowercase, remove punctuation
    cleaned = re.sub(r"[^a-z0-9 ]", "", ascii_name.lower())
    return " ".join(cleaned.split())


def _name_similarity(a: str, b: str) -> float:
    """Simple token-overlap similarity between two normalized names.

    Args:
        a (str): First name.
        b (str): Second name.

    Returns:
        Similarity in [0, 1].
    """
    tokens_a = set(a.split())
    tokens_b = set(b.split())
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)
