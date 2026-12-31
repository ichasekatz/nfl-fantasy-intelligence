"""Update local historical NFL data cache.

Probes nflverse (via nfl_data_py) for all available seasons,
fetches any not yet cached, and rebuilds the standardized parquet file.

Usage:
    # Incremental update (fetch only missing seasons):
    uv run python scripts/update_historical_data.py

    # Force re-fetch specific seasons:
    uv run python scripts/update_historical_data.py --force-seasons 2023 2024

    # Probe availability without downloading:
    uv run python scripts/update_historical_data.py --probe-only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_repo_root = Path(__file__).parents[1]
sys.path.insert(0, str(_repo_root / "src"))

from loguru import logger
from nfl_intelligence.ingestion.historical_loader import (
    _cached_seasons,
    _discover_available_seasons,
    update_historical_cache,
)


def main() -> None:
    """Run historical data update."""
    parser = argparse.ArgumentParser(description="Update historical NFL data cache")
    parser.add_argument("--force-seasons", type=int, nargs="+",
                        help="Force re-fetch these specific seasons")
    parser.add_argument("--max-seasons", type=int, default=None,
                        help="Limit total seasons to fetch (useful for first run)")
    parser.add_argument("--probe-only", action="store_true",
                        help="Only probe available seasons, do not download")
    args = parser.parse_args()

    cached = _cached_seasons()
    logger.info("Currently cached seasons: {}", cached)

    if args.probe_only:
        logger.info("Probing available seasons...")
        available = _discover_available_seasons()
        missing = [s for s in available if s not in cached]
        print(f"\nAvailable seasons ({len(available)}): {min(available) if available else '?'}"
              f"–{max(available) if available else '?'}")
        print(f"Cached: {len(cached)} seasons")
        print(f"Missing from cache: {missing}")
        return

    df = update_historical_cache(
        force_seasons=args.force_seasons,
        max_seasons=args.max_seasons,
    )

    if len(df) > 0:
        seasons = sorted(df["season"].unique().to_list()) if "season" in df.columns else []
        print(f"\nHistorical cache updated:")
        print(f"  Total rows: {len(df):,}")
        print(f"  Seasons: {min(seasons) if seasons else '?'}–{max(seasons) if seasons else '?'}")
        print(f"  Columns: {len(df.columns)}")
    else:
        print("No data fetched.")


if __name__ == "__main__":
    main()
