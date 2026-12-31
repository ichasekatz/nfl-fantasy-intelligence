"""Generate a data source availability matrix report.

Prints a Markdown table of all investigated data sources with their
availability, licensing, and integration status.

Usage:
    uv run python scripts/generate_data_inventory.py
    uv run python scripts/generate_data_inventory.py --output docs/data_sources.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer

_repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(_repo_root / "src"))

from nfl_intelligence.ingestion.data_source_inventory import (
    data_source_inventory,
    generate_inventory_report,
)

app = typer.Typer(help="Generate data source availability matrix")


@app.command()
def main(
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Write report to this file"
    ),
) -> None:
    """Generate and optionally save the data source inventory report."""
    report = generate_inventory_report(data_source_inventory)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report)
        typer.echo(f"Saved report to {output}")
    else:
        typer.echo(report)


if __name__ == "__main__":
    app()
