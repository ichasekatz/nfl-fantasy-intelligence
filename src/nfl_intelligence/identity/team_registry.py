"""NFL team identity resolution with historical name/abbreviation mapping."""

from __future__ import annotations

from dataclasses import dataclass, field


class UnknownTeamError(KeyError):
    """Raised when a team abbreviation cannot be resolved."""


@dataclass
class TeamRecord:
    """Canonical NFL team record.

    Attributes:
        canonical_abbr: Current canonical 2-3 letter abbreviation.
        display_name: Full franchise name (e.g., 'Las Vegas Raiders').
        conference: 'AFC' or 'NFC'.
        division: Division string (e.g., 'AFC West').
        stadium_type: One of 'outdoor', 'dome', or 'retractable'.
        city: Home city or metro area.
        historical_abbrs: All prior abbreviations used for this franchise.
    """

    canonical_abbr: str
    display_name: str
    conference: str
    division: str
    stadium_type: str
    city: str
    historical_abbrs: list[str] = field(default_factory=list)


# All 32 current NFL teams with historical aliases.
# historical_abbrs includes every alternate spelling nfl_data_py sources may emit.
_team_records: list[TeamRecord] = [
    # AFC East
    TeamRecord("BUF", "Buffalo Bills", "AFC", "AFC East", "outdoor", "Buffalo"),
    TeamRecord("MIA", "Miami Dolphins", "AFC", "AFC East", "outdoor", "Miami"),
    TeamRecord("NE", "New England Patriots", "AFC", "AFC East", "outdoor", "Foxborough", ["NWE", "NEP"]),
    TeamRecord("NYJ", "New York Jets", "AFC", "AFC East", "outdoor", "East Rutherford"),
    # AFC North
    TeamRecord("BAL", "Baltimore Ravens", "AFC", "AFC North", "outdoor", "Baltimore"),
    TeamRecord("CIN", "Cincinnati Bengals", "AFC", "AFC North", "outdoor", "Cincinnati"),
    TeamRecord("CLE", "Cleveland Browns", "AFC", "AFC North", "outdoor", "Cleveland"),
    TeamRecord("PIT", "Pittsburgh Steelers", "AFC", "AFC North", "outdoor", "Pittsburgh"),
    # AFC South
    TeamRecord("HOU", "Houston Texans", "AFC", "AFC South", "retractable", "Houston"),
    TeamRecord("IND", "Indianapolis Colts", "AFC", "AFC South", "dome", "Indianapolis"),
    TeamRecord("JAX", "Jacksonville Jaguars", "AFC", "AFC South", "outdoor", "Jacksonville", ["JAC"]),
    TeamRecord("TEN", "Tennessee Titans", "AFC", "AFC South", "outdoor", "Nashville", ["OTI"]),
    # AFC West
    TeamRecord("DEN", "Denver Broncos", "AFC", "AFC West", "outdoor", "Denver"),
    TeamRecord("KC", "Kansas City Chiefs", "AFC", "AFC West", "outdoor", "Kansas City", ["KAN", "KCC"]),
    TeamRecord("LAC", "Los Angeles Chargers", "AFC", "AFC West", "outdoor", "Los Angeles", ["SD", "SDG", "SAN"]),
    TeamRecord("LV", "Las Vegas Raiders", "AFC", "AFC West", "dome", "Las Vegas", ["OAK", "RAI"]),
    # NFC East
    TeamRecord("DAL", "Dallas Cowboys", "NFC", "NFC East", "retractable", "Arlington"),
    TeamRecord("NYG", "New York Giants", "NFC", "NFC East", "outdoor", "East Rutherford"),
    TeamRecord("PHI", "Philadelphia Eagles", "NFC", "NFC East", "outdoor", "Philadelphia"),
    TeamRecord("WAS", "Washington Commanders", "NFC", "NFC East", "outdoor", "Landover", ["WSH", "WFT"]),
    # NFC North
    TeamRecord("CHI", "Chicago Bears", "NFC", "NFC North", "outdoor", "Chicago"),
    TeamRecord("DET", "Detroit Lions", "NFC", "NFC North", "dome", "Detroit"),
    TeamRecord("GB", "Green Bay Packers", "NFC", "NFC North", "outdoor", "Green Bay", ["GNB"]),
    TeamRecord("MIN", "Minnesota Vikings", "NFC", "NFC North", "dome", "Minneapolis"),
    # NFC South
    TeamRecord("ATL", "Atlanta Falcons", "NFC", "NFC South", "retractable", "Atlanta"),
    TeamRecord("CAR", "Carolina Panthers", "NFC", "NFC South", "outdoor", "Charlotte"),
    TeamRecord("NO", "New Orleans Saints", "NFC", "NFC South", "dome", "New Orleans", ["NOR", "NOS"]),
    TeamRecord("TB", "Tampa Bay Buccaneers", "NFC", "NFC South", "outdoor", "Tampa", ["TAM"]),
    # NFC West
    TeamRecord("ARI", "Arizona Cardinals", "NFC", "NFC West", "retractable", "Glendale", ["ARZ", "CRD"]),
    TeamRecord("LAR", "Los Angeles Rams", "NFC", "NFC West", "dome", "Inglewood", ["STL", "RAM"]),
    TeamRecord("SF", "San Francisco 49ers", "NFC", "NFC West", "outdoor", "Santa Clara", ["SFO"]),
    TeamRecord("SEA", "Seattle Seahawks", "NFC", "NFC West", "outdoor", "Seattle"),
]


def _build_alias_map(records: list[TeamRecord]) -> dict[str, str]:
    """Build a flat alias-to-canonical map from all TeamRecords.

    Args:
        records: List of TeamRecord instances.

    Returns:
        Mapping from any known abbreviation to canonical_abbr.
    """
    alias_map: dict[str, str] = {}
    for rec in records:
        alias_map[rec.canonical_abbr.upper()] = rec.canonical_abbr
        for alias in rec.historical_abbrs:
            alias_map[alias.upper()] = rec.canonical_abbr
    return alias_map


class TeamRegistry:
    """Resolves NFL team abbreviations to canonical current abbreviations.

    Handles all historical franchise relocations and abbreviation changes
    (e.g., OAK → LV, SD → LAC, STL → LAR, WSH → WAS).
    """

    def __init__(self) -> None:
        """Initialize registry with all 32 current franchises."""
        self._records: dict[str, TeamRecord] = {
            rec.canonical_abbr: rec for rec in _team_records
        }
        self._alias_map: dict[str, str] = _build_alias_map(_team_records)

    def resolve_abbr(self, abbr: str, season: int = 9999) -> str:  # noqa: ARG002
        """Return canonical current abbreviation for any historical team abbr.

        Args:
            abbr: Team abbreviation (any era, case-insensitive).
            season: Season year (reserved for future era-aware logic).

        Returns:
            Canonical current abbreviation string.

        Raises:
            UnknownTeamError: If the abbreviation cannot be resolved.
        """
        canonical = self._alias_map.get(abbr.upper())
        if canonical is None:
            raise UnknownTeamError(f"Unknown team abbreviation: '{abbr}'")
        return canonical

    def get_stadium_type(self, abbr: str) -> str:
        """Return stadium type ('outdoor', 'dome', or 'retractable') for a team.

        Args:
            abbr: Team abbreviation (any era, case-insensitive).

        Returns:
            Stadium type string.

        Raises:
            UnknownTeamError: If the abbreviation cannot be resolved.
        """
        canonical = self.resolve_abbr(abbr)
        return self._records[canonical].stadium_type

    def get(self, abbr: str) -> TeamRecord:
        """Return the TeamRecord for a team abbreviation.

        Args:
            abbr: Team abbreviation (any era, case-insensitive).

        Returns:
            TeamRecord for the resolved team.

        Raises:
            UnknownTeamError: If the abbreviation cannot be resolved.
        """
        canonical = self.resolve_abbr(abbr)
        return self._records[canonical]

    def all_teams(self) -> list[TeamRecord]:
        """Return all 32 current team records.

        Returns:
            List of TeamRecord for all current franchises.
        """
        return list(self._records.values())

    def __len__(self) -> int:
        """Return total number of canonical teams (always 32)."""
        return len(self._records)
