"""Data ingestion layer for the NFL Intelligence Engine.

Provides adapters for downloading and caching NFL data from supported sources,
along with a structured inventory of all investigated data providers.

Public API:
    NflverseIngester: Downloads and caches data from nfl_data_py.
    NflverseStandardizer: Converts raw DataFrames to canonical schema.
    data_source_inventory: List of all investigated DataSourceRecord entries.
    generate_inventory_report: Renders the inventory as a Markdown table.
"""

from __future__ import annotations

from nfl_intelligence.ingestion.data_source_inventory import (
    DataSourceRecord,
    data_source_inventory,
    generate_inventory_report,
)
from nfl_intelligence.ingestion.nflverse import NflverseIngester, NflverseIngestionError
from nfl_intelligence.ingestion.standardizer import NflverseStandardizer, StandardizationError

__all__ = [
    "DataSourceRecord",
    "NflverseIngester",
    "NflverseIngestionError",
    "NflverseStandardizer",
    "StandardizationError",
    "data_source_inventory",
    "generate_inventory_report",
]
