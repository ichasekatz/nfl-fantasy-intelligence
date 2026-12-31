"""Fantasy scoring rules definitions and preset configurations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    pass


class ScoringConfigError(ValueError):
    """Raised when a scoring config file is invalid or missing required keys."""


@dataclass(frozen=True)
class ScoringRules:
    """Immutable fantasy scoring configuration.

    All point values are in fantasy points per unit unless otherwise noted.
    Defaults match a standard half-PPR league.

    Args:
        passing_yards_per_point: Points earned per passing yard (e.g. 0.04 = 1 pt/25 yds).
        passing_td_points: Points per passing touchdown.
        interception_points: Points per interception thrown (typically negative).
        sack_points: Points per sack taken (usually 0 in most leagues).
        two_point_conversion_points: Points per two-point conversion.
        rushing_yards_per_point: Points earned per rushing yard (0.1 = 1 pt/10 yds).
        rushing_td_points: Points per rushing touchdown.
        receiving_yards_per_point: Points earned per receiving yard.
        receiving_td_points: Points per receiving touchdown.
        reception_points: Points per reception (0 = standard, 0.5 = half-PPR, 1.0 = full-PPR).
        fumble_lost_points: Points per fumble lost (typically negative).
        passing_yards_bonus_threshold: Passing yard threshold for bonus (0 = no bonus).
        passing_yards_bonus_points: Bonus points when threshold is exceeded.
        rushing_yards_bonus_threshold: Rushing yard threshold for bonus (0 = no bonus).
        rushing_yards_bonus_points: Bonus points when rushing threshold is exceeded.
        receiving_yards_bonus_threshold: Receiving yard threshold for bonus (0 = no bonus).
        receiving_yards_bonus_points: Bonus points when receiving threshold is exceeded.
        te_reception_bonus: Extra points per reception for tight ends (TE premium).
    """

    passing_yards_per_point: float = 0.04
    passing_td_points: float = 4.0
    interception_points: float = -2.0
    sack_points: float = 0.0
    two_point_conversion_points: float = 2.0
    rushing_yards_per_point: float = 0.1
    rushing_td_points: float = 6.0
    receiving_yards_per_point: float = 0.1
    receiving_td_points: float = 6.0
    reception_points: float = 0.5
    fumble_lost_points: float = -2.0
    passing_yards_bonus_threshold: float = 300.0
    passing_yards_bonus_points: float = 0.0
    rushing_yards_bonus_threshold: float = 100.0
    rushing_yards_bonus_points: float = 0.0
    receiving_yards_bonus_threshold: float = 100.0
    receiving_yards_bonus_points: float = 0.0
    te_reception_bonus: float = 0.0

    @classmethod
    def standard(cls) -> ScoringRules:
        """Return standard (non-PPR) scoring: 0 points per reception.

        Returns:
            ScoringRules configured for standard scoring.
        """
        return cls(reception_points=0.0)

    @classmethod
    def half_ppr(cls) -> ScoringRules:
        """Return half-PPR scoring: 0.5 points per reception.

        Returns:
            ScoringRules configured for half-PPR scoring.
        """
        return cls(reception_points=0.5)

    @classmethod
    def full_ppr(cls) -> ScoringRules:
        """Return full-PPR scoring: 1.0 point per reception.

        Returns:
            ScoringRules configured for full-PPR scoring.
        """
        return cls(reception_points=1.0)

    @classmethod
    def te_premium(cls, base: ScoringRules | None = None, te_bonus: float = 0.5) -> ScoringRules:
        """Return scoring with tight-end reception premium applied to a base ruleset.

        Args:
            base: Base scoring rules to modify. Defaults to half_ppr if None.
            te_bonus: Extra points per TE reception, in fantasy points.

        Returns:
            ScoringRules with te_reception_bonus set.
        """
        source = base if base is not None else cls.half_ppr()
        return replace(source, te_reception_bonus=te_bonus)

    @classmethod
    def superflex(cls) -> ScoringRules:
        """Return superflex-compatible scoring (half-PPR base).

        Note:
            Superflex is a roster configuration, not a scoring rule change.
            Returns half-PPR defaults. QB scoring is unchanged.

        Returns:
            ScoringRules configured for a typical superflex half-PPR league.
        """
        return cls.half_ppr()

    @classmethod
    def six_point_passing_td(cls) -> ScoringRules:
        """Return half-PPR scoring with 6-point passing touchdowns.

        Returns:
            ScoringRules with passing_td_points=6.0.
        """
        return cls(reception_points=0.5, passing_td_points=6.0)

    @classmethod
    def from_yaml(cls, path: Path) -> ScoringRules:
        """Load scoring rules from a YAML configuration file.

        Args:
            path: Path to a YAML file containing scoring rule field names as keys.

        Returns:
            ScoringRules populated from the file.

        Raises:
            ScoringConfigError: If the file is missing, unreadable, or contains
                unknown fields.
        """
        if not path.exists():
            raise ScoringConfigError(f"Scoring config not found: {path}")
        raw = yaml.safe_load(path.read_text())
        if not isinstance(raw, dict):
            raise ScoringConfigError(f"Expected a YAML mapping in {path}, got {type(raw)}")
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        unknown = set(raw) - valid_fields
        if unknown:
            raise ScoringConfigError(f"Unknown scoring fields in {path}: {sorted(unknown)}")
        return cls(**raw)

    def to_dict(self) -> dict[str, float]:
        """Serialize all scoring rule values to a plain dictionary.

        Returns:
            Mapping of field name to numeric value.
        """
        return {f: getattr(self, f) for f in self.__dataclass_fields__}  # type: ignore[attr-defined]
