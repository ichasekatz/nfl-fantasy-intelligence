"""Probe all data sources for historical NFL season coverage.

Queries each data source to discover which seasons are available,
generates a coverage matrix, and outputs a JSON report with:
  - seasons available per source
  - earliest/latest season per source
  - columns available per season

Usage:
    uv run python scripts/probe_historical_coverage.py

Output: data/coverage/coverage_matrix.json
        data/coverage/coverage_matrix.csv (human-readable)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_repo_root = Path(__file__).parents[1]
sys.path.insert(0, str(_repo_root / "src"))

from loguru import logger

_OUTPUT_DIR = _repo_root / "data" / "coverage"


def _probe_nfl_data_py() -> dict:
    """Probe nfl_data_py for available seasons."""
    result: dict = {"source": "nfl_data_py", "seasons": [], "columns": {}}
    try:
        import nfl_data_py as nfl  # type: ignore[import]
    except ImportError:
        logger.warning("nfl_data_py not installed")
        result["error"] = "not_installed"
        return result

    # Try weekly data from 1999 onwards (nflverse data exists ~1999)
    candidate_seasons = list(range(1999, 2026))
    available = []
    sample_cols: dict[int, list[str]] = {}
    for season in candidate_seasons:
        try:
            df = nfl.import_weekly_data([season])
            if df is not None and len(df) > 0:
                available.append(season)
                sample_cols[season] = list(df.columns)[:20]  # first 20 cols
        except Exception:
            break  # stop at first failure (usually before data exists)

    result["seasons"] = available
    result["earliest"] = min(available) if available else None
    result["latest"] = max(available) if available else None
    result["columns_sample"] = sample_cols
    logger.info("nfl_data_py: {} seasons available ({}-{})",
                len(available),
                result.get("earliest"),
                result.get("latest"))
    return result


def _probe_nflverse_github() -> dict:
    """Probe nflverse GitHub CSV files for schedule coverage."""
    result: dict = {"source": "nflverse_github", "seasons": [], "columns": {}}
    try:
        import httpx  # type: ignore[import]
    except ImportError:
        result["error"] = "httpx_not_installed"
        return result

    # Games CSV on nflverse GitHub includes all historical seasons
    url = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
    try:
        resp = httpx.get(url, timeout=30.0, follow_redirects=True)
        resp.raise_for_status()
        import io
        import pandas as pd
        df = pd.read_csv(io.StringIO(resp.text))
        if "season" in df.columns:
            seasons = sorted(df["season"].dropna().unique().astype(int).tolist())
            result["seasons"] = seasons
            result["earliest"] = int(min(seasons))
            result["latest"] = int(max(seasons))
            result["n_games"] = int(len(df))
            result["columns"] = list(df.columns)
            logger.info("nflverse games.csv: {} seasons ({}-{}), {} games",
                        len(seasons), result["earliest"], result["latest"], result["n_games"])
    except Exception as exc:
        result["error"] = str(exc)
        logger.warning("nflverse GitHub probe failed: {}", exc)
    return result


def _probe_local_cache() -> dict:
    """Probe local parquet cache files for available data."""
    result: dict = {"source": "local_cache", "files": []}
    cache_dir = _repo_root / "data"
    parquet_files = list(cache_dir.rglob("*.parquet"))
    for f in parquet_files:
        try:
            import polars as pl
            meta = pl.read_parquet(f, n_rows=5)
            seasons = []
            if "season" in meta.columns:
                full = pl.read_parquet(f).select("season").unique()
                seasons = sorted(full["season"].to_list())
            result["files"].append({
                "path": str(f.relative_to(_repo_root)),
                "rows": None,  # skip full scan for speed
                "seasons": seasons,
                "columns": list(meta.columns),
            })
        except Exception as exc:
            result["files"].append({"path": str(f), "error": str(exc)})

    logger.info("Local cache: {} parquet files found", len(result["files"]))
    return result


def main() -> None:
    """Run all coverage probes and write report."""
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Probing data sources for historical NFL coverage...")
    t0 = time.time()

    probes = [
        _probe_nflverse_github,
        _probe_local_cache,
    ]

    # Optionally probe nfl_data_py (slow — downloads per season)
    if "--full" in sys.argv:
        probes.insert(0, _probe_nfl_data_py)
    else:
        logger.info("Skipping nfl_data_py season-by-season scan. Use --full to enable.")

    results = []
    for probe_fn in probes:
        try:
            result = probe_fn()
            results.append(result)
        except Exception as exc:
            logger.error("Probe {} failed: {}", probe_fn.__name__, exc)

    elapsed = time.time() - t0

    report = {
        "generated_at": __import__("datetime").datetime.utcnow().isoformat(),
        "elapsed_seconds": round(elapsed, 2),
        "sources": results,
    }

    json_path = _OUTPUT_DIR / "coverage_matrix.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Coverage report saved to {}", json_path)

    # Human-readable summary
    print("\n" + "=" * 60)
    print("HISTORICAL COVERAGE SUMMARY")
    print("=" * 60)
    for src in results:
        name = src.get("source", "?")
        seasons = src.get("seasons", [])
        earliest = src.get("earliest")
        latest = src.get("latest")
        n = len(seasons)
        err = src.get("error", "")
        if err:
            print(f"  {name}: ERROR — {err}")
        elif n > 0:
            print(f"  {name}: {n} seasons ({earliest}–{latest})")
        else:
            print(f"  {name}: no season data")

    files = results[-1].get("files", []) if results else []
    if files:
        print(f"\n  Local cache: {len(files)} parquet file(s)")
    print("=" * 60)


if __name__ == "__main__":
    main()
