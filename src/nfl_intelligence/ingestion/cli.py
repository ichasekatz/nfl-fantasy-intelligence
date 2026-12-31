"""CLI entry point for NFL Intelligence data ingestion.

Provides commands for fetching and caching data from supported sources,
and for inspecting the data source inventory.

Usage::

    nfl-ingest inventory
    nfl-ingest nflverse --seasons 2022 2023 --data-type weekly
    nfl-ingest nflverse --seasons 2022 2023 --data-type schedules
"""

from __future__ import annotations

from pathlib import Path

import typer
from loguru import logger
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from nfl_intelligence.ingestion.data_source_inventory import (
    data_source_inventory,
    generate_inventory_report,
)
from nfl_intelligence.ingestion.nflverse import NflverseIngester

app = typer.Typer(
    name="nfl-ingest",
    help="NFL Fantasy Intelligence — data ingestion commands.",
    add_completion=False,
)

_console = Console()

# Default data root relative to the repo root
_default_data_root = Path(__file__).resolve().parents[5] / "data"

# Valid data type keys for nflverse ingestion
_nflverse_data_types: dict[str, str] = {
    "weekly": "fetch_weekly_stats",
    "pbp": "fetch_play_by_play",
    "rosters": "fetch_rosters",
    "schedules": "fetch_schedules",
    "injuries": "fetch_injuries",
    "snap_counts": "fetch_snap_counts",
    "depth_charts": "fetch_depth_charts",
    "draft_picks": "fetch_draft_picks",
}


@app.command("inventory")
def cmd_inventory(
    markdown: bool = typer.Option(False, "--markdown", "-m", help="Print as raw Markdown instead of a rich table."),
) -> None:
    """Print the NFL data source inventory.

    Shows all investigated data sources with their licensing, historical coverage,
    and integration priority.
    """
    if markdown:
        report = generate_inventory_report(data_source_inventory)
        _console.print(Markdown(report))
        return

    table = Table(title="NFL Data Source Inventory", show_lines=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("Name", style="bold cyan")
    table.add_column("Seasons")
    table.add_column("Priority", justify="center")
    table.add_column("Free", justify="center")
    table.add_column("API Key", justify="center")
    table.add_column("Status")

    for i, src in enumerate(data_source_inventory, start=1):
        seasons = f"{src.available_seasons[0]}–{src.available_seasons[1]}"
        free = "[green]✓[/green]" if src.is_free else "[red]✗[/red]"
        key = "Required" if src.requires_api_key else "No"
        status_color = {
            "verified": "green",
            "partially_verified": "yellow",
            "unverified": "red",
        }.get(src.validation_status, "white")
        table.add_row(
            str(i),
            src.name,
            seasons,
            str(src.integration_priority),
            free,
            key,
            f"[{status_color}]{src.validation_status}[/{status_color}]",
        )

    _console.print(table)


@app.command("nflverse")
def cmd_nflverse(
    seasons: list[int] = typer.Option(..., "--seasons", "-s", help="NFL seasons to fetch (e.g. --seasons 2022 2023)."),
    data_type: str = typer.Option(
        "weekly",
        "--data-type",
        "-t",
        help=f"Type of data to fetch. One of: {', '.join(_nflverse_data_types)}.",
    ),
    data_root: Path = typer.Option(
        _default_data_root,
        "--data-root",
        envvar="NFL_DATA_ROOT",
        help="Root directory for data storage.",
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable local caching; always re-download."),
) -> None:
    """Fetch data from nflverse (nfl_data_py) and cache locally as Parquet.

    Examples::

        nfl-ingest nflverse --seasons 2022 2023 --data-type weekly
        nfl-ingest nflverse --seasons 2022 --data-type pbp
    """
    if data_type not in _nflverse_data_types:
        _console.print(f"[red]Unknown data type: '{data_type}'. Valid options: {list(_nflverse_data_types)}[/red]")
        raise typer.Exit(code=1)

    method_name = _nflverse_data_types[data_type]
    _console.print(f"[bold]Fetching nflverse '{data_type}' for seasons: {seasons}[/bold]")
    _console.print(f"  Data root: {data_root}")
    _console.print(f"  Cache: {'disabled' if no_cache else 'enabled'}")

    ingester = NflverseIngester(data_root=data_root, cache_raw=not no_cache)
    fetch_fn = getattr(ingester, method_name)

    try:
        df = fetch_fn(seasons)
    except Exception as exc:
        logger.exception("Ingestion failed")
        _console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(code=1) from exc

    _console.print(f"[green]✓ Done. Fetched {df.height:,} rows × {df.width} columns.[/green]")
    if df.height > 0:
        _console.print(f"  Columns: {df.columns[:10]}{'...' if df.width > 10 else ''}")


if __name__ == "__main__":
    app()
