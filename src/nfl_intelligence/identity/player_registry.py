"""Cross-provider NFL player identity resolution and canonical registry."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import polars as pl


class PlayerNotFoundError(KeyError):
    """Raised when a player cannot be resolved in the registry."""


@dataclass
class PlayerRecord:
    """Canonical player record with cross-provider ID mappings.

    Attributes:
        canonical_id: Stable internal identifier (uses gsis_id as primary key).
        gsis_id: NFL GSIS (Game Statistics and Information System) player ID.
        pfr_id: Pro Football Reference player ID.
        pff_id: Pro Football Focus player ID (optional, requires commercial data).
        sleeper_id: Sleeper fantasy platform player ID.
        name: Full player name as 'First Last'.
        position: NFL position abbreviation (QB, RB, WR, TE, K, DST, etc.).
        birth_date: ISO 8601 date string (YYYY-MM-DD) or None if unknown.
        college: College or university attended, or None.
        draft_year: NFL Draft year, or None if undrafted/unknown.
        draft_pick: Overall draft pick number, or None if undrafted/unknown.
    """

    canonical_id: str
    gsis_id: str | None
    pfr_id: str | None
    pff_id: str | None
    sleeper_id: str | None
    name: str
    position: str
    birth_date: str | None
    college: str | None
    draft_year: int | None
    draft_pick: int | None


class PlayerRegistry:
    """Maintains canonical NFL player identifiers and cross-provider ID mappings.

    Canonical IDs are the GSIS player ID when available, since nfl_data_py uses
    GSIS as its primary key. All lookups ultimately resolve to the canonical_id.
    """

    def __init__(self) -> None:
        """Initialize an empty player registry."""
        self._players: dict[str, PlayerRecord] = {}
        self._gsis_index: dict[str, str] = {}
        self._name_team_index: dict[tuple[str, str, int], str] = {}

    def load_from_nfl_data_py(self, rosters: pl.DataFrame) -> None:
        """Populate registry from nfl_data_py roster DataFrame.

        Expects columns: gsis_id, player_name, position, team, season,
        birth_date (optional), college (optional), entry_year (optional),
        draft_number (optional), pfr_id (optional), sleeper_id (optional).

        Args:
            rosters (pl.DataFrame): Weekly roster data from nfl_data_py.
        """
        import polars as pl  # noqa: F401 — import inside to keep module-level light

        col = rosters.columns
        for row in rosters.iter_rows(named=True):
            gsis_id = row.get("gsis_id") or None
            if not gsis_id:
                continue

            canonical_id = gsis_id
            record = PlayerRecord(
                canonical_id=canonical_id,
                gsis_id=gsis_id,
                pfr_id=row.get("pfr_id") if "pfr_id" in col else None,
                pff_id=None,
                sleeper_id=row.get("sleeper_id") if "sleeper_id" in col else None,
                name=row.get("player_name") or row.get("full_name") or "",
                position=row.get("position") or "",
                birth_date=row.get("birth_date") if "birth_date" in col else None,
                college=row.get("college") if "college" in col else None,
                draft_year=row.get("entry_year") if "entry_year" in col else None,
                draft_pick=row.get("draft_number") if "draft_number" in col else None,
            )
            self._players[canonical_id] = record
            self._gsis_index[gsis_id] = canonical_id

            name = record.name
            team = row.get("team") or ""
            season = row.get("season") or 0
            if name and team and season:
                self._name_team_index[(name.lower(), team.upper(), int(season))] = canonical_id

    def resolve_gsis_id(self, gsis_id: str) -> str | None:
        """Return the canonical player ID for a GSIS ID.

        Args:
            gsis_id: NFL GSIS player identifier.

        Returns:
            Canonical player ID string, or None if not found.
        """
        return self._gsis_index.get(gsis_id)

    def resolve_name_team(self, name: str, team: str, season: int) -> str | None:
        """Resolve a player by name, team, and season with fuzzy fallback.

        Tries exact match first, then case-insensitive partial match.

        Args:
            name: Player full name.
            team: Team abbreviation.
            season: NFL season year.

        Returns:
            Canonical player ID, or None if no match found.
        """
        key = (name.lower(), team.upper(), season)
        if key in self._name_team_index:
            return self._name_team_index[key]

        # Fuzzy fallback: match by name substring within same season
        name_lower = name.lower()
        candidates = [
            cid
            for (n, t, s), cid in self._name_team_index.items()
            if s == season and name_lower in n
        ]
        return candidates[0] if len(candidates) == 1 else None

    def get(self, canonical_id: str) -> PlayerRecord:
        """Return the PlayerRecord for a canonical ID.

        Args:
            canonical_id: Canonical player identifier.

        Returns:
            PlayerRecord for the player.

        Raises:
            PlayerNotFoundError: If canonical_id is not in the registry.
        """
        if canonical_id not in self._players:
            raise PlayerNotFoundError(canonical_id)
        return self._players[canonical_id]

    def __len__(self) -> int:
        """Return number of players in the registry."""
        return len(self._players)

    def save(self, path: Path) -> None:
        """Serialize registry to JSON.

        Args:
            path: Destination file path (creates parent dirs if needed).
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {cid: asdict(rec) for cid, rec in self._players.items()}
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: Path) -> PlayerRegistry:
        """Deserialize registry from JSON file.

        Args:
            path: Source JSON file path.

        Returns:
            Populated PlayerRegistry instance.

        Raises:
            FileNotFoundError: If path does not exist.
        """
        raw = json.loads(path.read_text())
        registry = cls()
        for cid, rec_dict in raw.items():
            rec = PlayerRecord(**rec_dict)
            registry._players[cid] = rec
            if rec.gsis_id:
                registry._gsis_index[rec.gsis_id] = cid
        return registry
