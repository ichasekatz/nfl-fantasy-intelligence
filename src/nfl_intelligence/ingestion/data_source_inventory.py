"""NFL data source inventory.

Catalogs all data sources investigated for this project, including licensing,
historical coverage, granularity, access requirements, and integration status.

Usage::

    from nfl_intelligence.ingestion.data_source_inventory import (
        data_source_inventory,
        generate_inventory_report,
    )
    print(generate_inventory_report(data_source_inventory))
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DataSourceRecord:
    """Structured metadata for a single NFL data source.

    Attributes:
        name: Human-readable dataset name.
        provider: Organization or project providing the data.
        url: Primary URL for dataset access or documentation.
        available_seasons: Inclusive range (first_season, last_season).
        granularity: Finest available data granularity (e.g. "play", "player-week", "game").
        fields: Representative list of key statistical fields available.
        licensing: License name or summary (e.g. "CC BY-NC 4.0", "Commercial", "Free/MIT").
        access_restrictions: Description of access barriers if any.
        update_frequency: How often the data is refreshed (e.g. "weekly", "daily", "annual").
        estimated_volume_gb: Approximate uncompressed volume in GB (float).
        integration_priority: 1 (highest) to 5 (lowest) priority for integration.
        validation_status: One of "verified", "unverified", "partially_verified".
        known_limitations: Notable gaps, caveats, or quality issues.
        is_free: Whether the dataset is freely accessible without payment.
        requires_api_key: Whether an API key or registration is required.
    """

    name: str
    provider: str
    url: str
    available_seasons: tuple[int, int]
    granularity: str
    fields: list[str]
    licensing: str
    access_restrictions: str
    update_frequency: str
    estimated_volume_gb: float
    integration_priority: int
    validation_status: str
    known_limitations: str
    is_free: bool
    requires_api_key: bool


# ── Inventory ──────────────────────────────────────────────────────────────

data_source_inventory: list[DataSourceRecord] = [
    DataSourceRecord(
        name="nflverse / nfl_data_py",
        provider="nflverse open-source project",
        url="https://github.com/nflverse/nfl_data_py",
        available_seasons=(1999, 2024),
        granularity="player-week (weekly stats), play (PBP)",
        fields=[
            "completions", "pass_attempts", "pass_yards", "pass_tds", "interceptions",
            "rush_attempts", "rush_yards", "rush_tds", "targets", "receptions",
            "recv_yards", "recv_tds", "fantasy_points_std", "fantasy_points_ppr",
            "pass_epa", "rush_epa", "recv_epa", "cpoe", "air_yards", "yac",
            "snap_counts", "depth_charts", "rosters", "schedules", "injuries",
            "draft_picks", "combine_data",
        ],
        licensing="CC BY-SA 4.0 (open)",
        access_restrictions="None — public pip package",
        update_frequency="weekly (during season), annual backfill",
        estimated_volume_gb=15.0,
        integration_priority=1,
        validation_status="verified",
        known_limitations=(
            "PBP tracking data (NGS-derived) available from 2016+. "
            "CPOE and advanced passing metrics from 2006+. "
            "Snap counts from 2012+. Depth charts from 2001+."
        ),
        is_free=True,
        requires_api_key=False,
    ),
    DataSourceRecord(
        name="Pro Football Reference",
        provider="Sports Reference LLC",
        url="https://www.pro-football-reference.com",
        available_seasons=(1920, 2024),
        granularity="player-game, team-game, play (limited)",
        fields=[
            "passing_stats", "rushing_stats", "receiving_stats", "defense_stats",
            "kicking_stats", "game_logs", "team_stats", "drive_data",
            "advanced_passing", "advanced_rushing", "advanced_receiving",
        ],
        licensing="Terms of Service — scraping rate-limited; bulk download prohibited",
        access_restrictions=(
            "No commercial scraping. Rate limit enforced. "
            "Stathead subscription required for bulk/advanced queries."
        ),
        update_frequency="daily (during season)",
        estimated_volume_gb=5.0,
        integration_priority=2,
        validation_status="partially_verified",
        known_limitations=(
            "ToS restricts automated bulk collection. Advanced metrics (NGS-style) "
            "not available. Play-level data limited."
        ),
        is_free=True,
        requires_api_key=False,
    ),
    DataSourceRecord(
        name="NFL Next Gen Stats (NGS)",
        provider="NFL / Amazon Web Services",
        url="https://nextgenstats.nfl.com",
        available_seasons=(2016, 2024),
        granularity="player-week, play-level tracking",
        fields=[
            "completion_percentage_above_expectation", "time_to_throw",
            "aggressiveness", "air_yards_to_sticks", "rushing_yards_over_expected",
            "efficiency", "percent_attempts_gte_eight_defenders", "avg_time_to_los",
            "separation", "catch_percentage", "avg_cushion", "avg_intended_air_yards",
        ],
        licensing="NFL proprietary — partnership or DataSport API key required",
        access_restrictions="Requires NFL Media partnership or licensed API access via DataSport.",
        update_frequency="weekly (during season)",
        estimated_volume_gb=2.0,
        integration_priority=2,
        validation_status="partially_verified",
        known_limitations=(
            "Only available 2016+. Tracking data resolution limited compared to "
            "Second Spectrum/Hawk-Eye. Subset exposed through nflreadr."
        ),
        is_free=False,
        requires_api_key=True,
    ),
    DataSourceRecord(
        name="Pro Football Focus (PFF)",
        provider="Pro Football Focus",
        url="https://www.pff.com",
        available_seasons=(2006, 2024),
        granularity="player-game, play-level grades and charting",
        fields=[
            "overall_grade", "pass_block_grade", "run_block_grade",
            "coverage_grade", "pass_rush_grade", "run_defense_grade",
            "receiving_grade", "rushing_grade", "passing_grade",
            "coverage_assignments", "route_data", "pressure_data",
            "turnover_worthy_plays", "big_time_throws",
        ],
        licensing="Commercial subscription required",
        access_restrictions=(
            "Paid API or data export license. "
            "User-exported CSV files usable per license terms."
        ),
        update_frequency="weekly (during season)",
        estimated_volume_gb=20.0,
        integration_priority=2,
        validation_status="unverified",
        known_limitations=(
            "Proprietary methodology; grades are subjective estimates. "
            "Historical coverage data quality varies by season. "
            "Cannot redistribute through the public API."
        ),
        is_free=False,
        requires_api_key=True,
    ),
    DataSourceRecord(
        name="FTN Charting Dataset",
        provider="FTN Fantasy / Josh Hermsmeyer",
        url="https://github.com/nflverse/nflverse-data/tree/master/data/ftn_charting",
        available_seasons=(2022, 2024),
        granularity="play-level charting",
        fields=[
            "is_motion", "is_play_action", "is_qb_out_of_pocket",
            "is_scramble", "n_offense_backfield", "n_pass_rushers",
            "is_rpo", "route", "coverage_type",
        ],
        licensing="CC BY-SA 4.0 (open) — distributed via nflverse",
        access_restrictions="None — available through nflreadr/nflverse",
        update_frequency="weekly (during season)",
        estimated_volume_gb=0.5,
        integration_priority=2,
        validation_status="partially_verified",
        known_limitations=(
            "Only 2022+ season coverage. Human-charted; some play types have "
            "higher error rates. Coverage classification not as granular as PFF."
        ),
        is_free=True,
        requires_api_key=False,
    ),
    DataSourceRecord(
        name="NOAA Historical Weather Data",
        provider="NOAA / National Centers for Environmental Information",
        url="https://www.ncei.noaa.gov/cdo-web/api/v2/",
        available_seasons=(1940, 2024),
        granularity="hourly station observations",
        fields=[
            "temperature_f", "wind_speed_mph", "wind_direction_deg",
            "precipitation_in", "snow_depth_in", "humidity_pct",
            "pressure_mb", "visibility_miles",
        ],
        licensing="Public domain (US government data)",
        access_restrictions="Free API token required (registration at ncei.noaa.gov)",
        update_frequency="daily",
        estimated_volume_gb=1.0,
        integration_priority=3,
        validation_status="partially_verified",
        known_limitations=(
            "Must match stadium lat/lon to nearest weather station. "
            "Indoor/dome games trivially impacted. "
            "Historical game-time conditions require station matching."
        ),
        is_free=True,
        requires_api_key=True,
    ),
    DataSourceRecord(
        name="The-Odds-API (Betting Lines)",
        provider="The-Odds-API",
        url="https://the-odds-api.com",
        available_seasons=(2010, 2024),
        granularity="game-level (spread, total, moneyline)",
        fields=[
            "spread_line", "total_line", "home_moneyline", "away_moneyline",
            "over_odds", "under_odds", "opening_line", "closing_line",
        ],
        licensing="Freemium — 500 free requests/month; paid plans for history",
        access_restrictions="API key required; historical data requires paid plan",
        update_frequency="real-time (line movements)",
        estimated_volume_gb=0.2,
        integration_priority=3,
        validation_status="unverified",
        known_limitations=(
            "Only legal/publicly listed betting markets. "
            "Historical coverage varies by season and market. "
            "Must use opening lines for point-in-time correctness, not closing lines."
        ),
        is_free=False,
        requires_api_key=True,
    ),
    DataSourceRecord(
        name="NFL Big Data Bowl",
        provider="NFL / Kaggle",
        url="https://www.kaggle.com/competitions/nfl-big-data-bowl-2024",
        available_seasons=(2017, 2023),
        granularity="play-level tracking (10 Hz player position data)",
        fields=[
            "x", "y", "s", "a", "dis", "o", "dir",
            "event", "nfl_id", "display_name", "jersey_number",
            "position", "team", "play_id", "game_id",
        ],
        licensing="CC BY-NC 4.0 (non-commercial research)",
        access_restrictions="Kaggle account required; non-commercial use only",
        update_frequency="annual (new competition each year)",
        estimated_volume_gb=50.0,
        integration_priority=4,
        validation_status="partially_verified",
        known_limitations=(
            "Non-commercial license only. Extremely large (~50GB uncompressed). "
            "Coverage varies by competition year. "
            "High compute cost to process full tracking data."
        ),
        is_free=True,
        requires_api_key=False,
    ),
    DataSourceRecord(
        name="Sleeper API",
        provider="Sleeper",
        url="https://docs.sleeper.com",
        available_seasons=(2017, 2024),
        granularity="player-week (projections and stats), dynasty context",
        fields=[
            "projected_fantasy_points", "player_stats", "player_projections",
            "roster_positions", "trade_values", "player_metadata",
            "nfl_state", "trending_players",
        ],
        licensing="Free public API — no commercial redistribution",
        access_restrictions="No authentication required for read endpoints",
        update_frequency="weekly (during season), daily for in-season",
        estimated_volume_gb=0.5,
        integration_priority=4,
        validation_status="unverified",
        known_limitations=(
            "Projections are third-party aggregated, not original models. "
            "Limited historical depth. Best for current-season and dynasty context."
        ),
        is_free=True,
        requires_api_key=False,
    ),
    DataSourceRecord(
        name="FantasyPros Expert Consensus Rankings",
        provider="FantasyPros",
        url="https://www.fantasypros.com/nfl/rankings/",
        available_seasons=(2010, 2024),
        granularity="player-week (expert consensus projections and rankings)",
        fields=[
            "ecr_rank", "best_rank", "worst_rank", "avg_rank", "std_dev",
            "projected_points", "expert_projections",
        ],
        licensing="Partial — public rankings accessible; API requires paid plan",
        access_restrictions="API key required for programmatic access; scraping ToS-restricted",
        update_frequency="daily (during season)",
        estimated_volume_gb=0.3,
        integration_priority=4,
        validation_status="unverified",
        known_limitations=(
            "Expert consensus is not an independent forecast — it aggregates human bias. "
            "Historical ECR data limited via free tier. "
            "Must not use as a training target (data leakage risk if experts see same signals)."
        ),
        is_free=False,
        requires_api_key=True,
    ),
]


def generate_inventory_report(inventory: list[DataSourceRecord]) -> str:
    """Generate a Markdown table summarizing the data source inventory.

    Args:
        inventory: List of DataSourceRecord entries to include.

    Returns:
        A Markdown-formatted string with one row per data source.
    """
    header = (
        "| # | Name | Provider | Seasons | Granularity | Priority | Free | API Key | Status |\n"
        "|---|------|----------|---------|-------------|----------|------|---------|--------|\n"
    )
    rows: list[str] = []
    for i, src in enumerate(inventory, start=1):
        seasons = f"{src.available_seasons[0]}–{src.available_seasons[1]}"
        free = "✓" if src.is_free else "✗"
        key = "Required" if src.requires_api_key else "No"
        rows.append(
            f"| {i} | **{src.name}** | {src.provider} | {seasons} "
            f"| {src.granularity} | {src.integration_priority} | {free} | {key} | {src.validation_status} |"
        )

    return "## NFL Data Source Inventory\n\n" + header + "\n".join(rows) + "\n"
